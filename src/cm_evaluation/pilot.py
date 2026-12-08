"""Fixed-seed pilot subset and cost estimate. Does not change scoring."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Optional, Sequence

from cm_evaluation.items import item_n_frames

PILOT_SEED = 20261129
SHORT_FRAME_MAX = 8
DEFAULT_PER_CONSTRUCT = 8

# construct, question_style, single|seq, template_mode, diagnostic_subset, weight
# Multiple choice only. Within a construct, items are split over its rows in
# proportion to these weights (the original pilot's quotas), so concise and
# verbose stay balanced and each template keeps its share.
# survey_based_route_planning has no letter items in the current split.
PILOT_QUOTAS: tuple[tuple[Any, ...], ...] = (
    ("egocentric_encoding", "concise", "single", None, None, 2),
    ("egocentric_encoding", "verbose", "single", None, None, 2),
    ("egocentric_encoding", "concise", "seq", "recall_relation", None, 3),
    ("egocentric_encoding", "verbose", "seq", "recall_relation", None, 3),
    ("invisible_displacement", "concise", "seq", "recall_direction", None, 4),
    ("invisible_displacement", "verbose", "seq", "recall_direction", None, 4),
    ("perspective_taking", "concise", "seq", None, None, 4),
    ("perspective_taking", "verbose", "seq", None, None, 4),
    ("spatial_updating", "concise", "seq", None, None, 4),
    ("spatial_updating", "verbose", "seq", None, None, 4),
    ("spatial_working_memory", "concise", "seq", "heading_change", None, 2),
    ("spatial_working_memory", "verbose", "seq", "heading_change", None, 2),
    ("spatial_working_memory", "concise", "seq", "recall_count", None, 2),
    ("spatial_working_memory", "verbose", "seq", "recall_count", None, 2),
    ("route_knowledge", "concise", "seq", "route_mc", None, 4),
    ("route_knowledge", "verbose", "seq", "route_mc", None, 4),
)

# Standard short-context prices, USD per 1M tokens. Official pages, 2026-11-29.
# Output price includes reasoning tokens. Cache, batch, and long-context rates are not used.
MODEL_PRICES_USD_PER_MTOK: dict[str, dict[str, float]] = {
    "gpt-6.2-astra": {"input": 8.0, "output": 40.0},
    "gpt-6.1-terra": {"input": 1.0, "output": 5.0},
    "claude-opus-5-5": {"input": 4.0, "output": 20.0},
    "claude-fable-5-2": {"input": 8.0, "output": 40.0},
}

# Published patch multiplier for the gpt-6-astra family. The vision guide's sizing
# table names gpt-6-astra, not gpt-6.2-astra or gpt-6.1-terra. Smoke usage is the check.
OPENAI_PATCH_MULTIPLIER = 1.2


def load_item_id_list(path: str | Path) -> list[str]:
    payload = json.loads(Path(path).read_text())
    if isinstance(payload, list):
        ids = payload
    elif isinstance(payload, dict) and isinstance(payload.get("item_ids"), list):
        ids = payload["item_ids"]
    else:
        raise ValueError(f"{path} must be a JSON list or an object with item_ids.")
    if not ids:
        raise ValueError(f"{path} has no item ids.")
    ids = [str(item_id) for item_id in ids]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path} has duplicate item ids.")
    return ids


def take_item_ids(
    items: Sequence[dict[str, Any]],
    item_ids: Sequence[str],
) -> list[dict[str, Any]]:
    """Return items in ``item_ids`` order. Raises if any id is missing."""
    by_id = {str(item.get("item_id")): item for item in items}
    missing = [item_id for item_id in item_ids if item_id not in by_id]
    if missing:
        preview = ", ".join(missing[:5])
        raise ValueError(
            f"{len(missing)} item ids were not in the filtered items ({preview}). "
            "Free-action ids need --include-class4."
        )
    return [by_id[item_id] for item_id in item_ids]


def _quota_key(item: dict[str, Any]) -> tuple[Any, ...]:
    context = item.get("context") if isinstance(item.get("context"), dict) else {}
    kind = "single" if item_n_frames(item) == 1 else "seq"
    return (
        item.get("construct"),
        item.get("question_style"),
        kind,
        context.get("template_mode"),
        context.get("diagnostic_subset"),
    )


def _draw(pool: Sequence[dict[str, Any]], n: int, rng: random.Random) -> list[dict[str, Any]]:
    ordered = sorted(pool, key=lambda item: str(item.get("item_id")))
    if n > len(ordered):
        raise ValueError(f"Need {n} items, found {len(ordered)}.")
    if n < 2:
        picked = rng.sample(ordered, n)
    else:
        short = [item for item in ordered if item_n_frames(item) <= SHORT_FRAME_MAX]
        long = [item for item in ordered if item_n_frames(item) > SHORT_FRAME_MAX]
        if not short or not long:
            picked = rng.sample(ordered, n)
        else:
            n_long = min(len(long), n // 2)
            n_short = min(len(short), n - n_long)
            if n_short + n_long < n:
                n_short = min(len(short), n_short + (n - n_short - n_long))
            if n_short + n_long < n:
                n_long = min(len(long), n - n_short)
            picked = rng.sample(short, n_short) + rng.sample(long, n_long)
    return sorted(picked, key=lambda item: str(item.get("item_id")))


def split_quota(per_construct: int, weights: Sequence[int]) -> list[int]:
    """Split ``per_construct`` over rows by weight (largest remainder, earlier rows first)."""
    total = sum(weights)
    exact = [per_construct * w / total for w in weights]
    counts = [math.floor(x) for x in exact]
    order = sorted(range(len(weights)), key=lambda i: (-(exact[i] - counts[i]), i))
    for i in order[: per_construct - sum(counts)]:
        counts[i] += 1
    return counts


def select_items(
    items: Sequence[dict[str, Any]],
    *,
    per_construct: int = DEFAULT_PER_CONSTRUCT,
    seed: int = PILOT_SEED,
    quotas: Sequence[tuple[Any, ...]] = PILOT_QUOTAS,
    strict: bool = False,
    shortfalls: Optional[list[str]] = None,
) -> list[dict[str, Any]]:
    """Draw ``per_construct`` items for each construct. Same inputs, same items.

    A row with too few items passes the rest to the other rows of its construct.
    If the construct as a whole is short, ``strict`` raises; otherwise it takes
    what exists and appends a note to ``shortfalls``.
    """
    if per_construct < 1:
        raise ValueError("per_construct must be >= 1.")
    ok = [item for item in items if item.get("status") == "ok"]
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for item in ok:
        groups.setdefault(_quota_key(item), []).append(item)

    by_construct: dict[str, list[tuple[Any, ...]]] = {}
    for row in quotas:
        by_construct.setdefault(row[0], []).append(row)

    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    for construct, rows in by_construct.items():
        pools = [groups.get(tuple(row[:-1]), []) for row in rows]
        counts = split_quota(per_construct, [row[-1] for row in rows])
        counts = [min(c, len(pool)) for c, pool in zip(counts, pools)]
        missing = per_construct - sum(counts)
        for i, pool in enumerate(pools):
            if missing <= 0:
                break
            extra = min(missing, len(pool) - counts[i])
            counts[i] += extra
            missing -= extra
        if missing > 0:
            found = sum(counts)
            if strict:
                raise ValueError(f"{construct} needs {per_construct} items, found {found}.")
            if shortfalls is not None:
                shortfalls.append(f"{construct}: wanted {per_construct}, found {found}")
        for pool, n in zip(pools, counts):
            if n:
                selected.extend(_draw(pool, n, rng))
    return selected


TIERS = ("easy", "medium", "hard")
# Left out of tiered splits: SWM count answers are almost all "2" (E1: 23 of 24),
# so an always-"2" reply beats every model and the template measures nothing.
TIER_EXCLUDED_TEMPLATES = ("recall_count",)


def item_tier(item: dict[str, Any]) -> Optional[str]:
    """Stored ``difficulty_tier``, else the tier cm-benchmark computes from the context.

    Computing needs a cm-benchmark with ``generation.difficulty`` and its
    ``configs/generation.yaml``; without them an item lacking the field has no tier.
    """
    if "difficulty_tier" in item:
        return item.get("difficulty_tier")
    try:
        from cm_benchmark.generation.difficulty import item_difficulty_tier

        return item_difficulty_tier(item)
    except (ImportError, OSError, KeyError):
        return None


def select_by_tier(
    items: Sequence[dict[str, Any]],
    *,
    per_tier: int,
    seed: int = PILOT_SEED,
    question_style: Optional[str] = "concise",
    exclude_templates: Sequence[str] = TIER_EXCLUDED_TEMPLATES,
    shortfalls: Optional[list[str]] = None,
) -> list[dict[str, Any]]:
    """Draw ``per_tier`` items for each (construct, difficulty tier). Same inputs, same items.

    Only ok items of ``question_style`` (None = any) with a tier are drawn. Frame
    variants of one question (same ``frame_group_id``) count once: the variant
    with the most frames is kept, so a split never pays twice for a question.
    A cell with fewer items gives what it has and appends a note to ``shortfalls``.
    """
    if per_tier < 1:
        raise ValueError("per_tier must be >= 1.")
    excluded = set(exclude_templates)
    best: dict[str, dict[str, Any]] = {}
    for item in items:
        context = item.get("context") if isinstance(item.get("context"), dict) else {}
        if item.get("status") != "ok" or context.get("template_mode") in excluded:
            continue
        if context.get("diagnostic_subset"):
            continue
        if question_style is not None and item.get("question_style") != question_style:
            continue
        key = str(item.get("frame_group_id") or item.get("item_id"))
        kept = best.get(key)
        if kept is None or (item_n_frames(item), str(item.get("item_id"))) > (
            item_n_frames(kept),
            str(kept.get("item_id")),
        ):
            best[key] = item
    cells: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for item in best.values():
        tier = item_tier(item)
        if tier in TIERS:
            cells.setdefault((str(item.get("construct")), tier), []).append(item)
    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    for construct in sorted({c for c, _ in cells}):
        for tier in TIERS:
            pool = sorted(cells.get((construct, tier), []), key=lambda it: str(it.get("item_id")))
            n = min(per_tier, len(pool))
            if n < per_tier and shortfalls is not None:
                shortfalls.append(f"{construct} / {tier}: wanted {per_tier}, found {len(pool)}")
            selected.extend(sorted(rng.sample(pool, n), key=lambda it: str(it.get("item_id"))))
    return selected


def n_by_cell(items: Sequence[dict[str, Any]]) -> dict[str, int]:
    """``"construct / tier"`` -> number of items."""
    counts: dict[str, int] = {}
    for item in items:
        key = f"{item.get('construct')} / {item_tier(item)}"
        counts[key] = counts.get(key, 0) + 1
    return counts


def selection_manifest(
    items: Sequence[dict[str, Any]],
    *,
    seed: int = PILOT_SEED,
    per_construct: int = DEFAULT_PER_CONSTRUCT,
) -> dict[str, Any]:
    ids = [str(item.get("item_id")) for item in items]
    single = [item for item in items if item_n_frames(item) == 1]
    sequential = [item for item in items if item_n_frames(item) > 1]
    longest = max(sequential, key=item_n_frames) if sequential else None
    smoke = []
    if single:
        smoke.append(str(single[0]["item_id"]))
    if longest is not None:
        smoke.append(str(longest["item_id"]))
    counts: dict[str, int] = {}
    for item in items:
        name = str(item.get("construct"))
        counts[name] = counts.get(name, 0) + 1
    return {
        "seed": seed,
        "per_construct": per_construct,
        "n": len(items),
        "n_by_construct": counts,
        "item_ids": ids,
        "smoke_item_ids": smoke,
        "include_class4": False,
        "frame_selection": "all",
    }


def openai_image_tokens(width: int, height: int, multiplier: float = OPENAI_PATCH_MULTIPLIER) -> int:
    """Billable image tokens at original size: 32px patches, then the model multiplier.

    No resize is applied. These frames are far under the published 30,000-patch
    rejection limit and the 65,535px side limit.
    """
    patches = math.ceil(width / 32) * math.ceil(height / 32)
    return math.ceil(patches * multiplier)


def anthropic_image_tokens(width: int, height: int) -> int:
    """Visual tokens for Claude 4.7 and later: 28px patches, no downscale under the cap."""
    return math.ceil(width / 28) * math.ceil(height / 28)


def estimate_cost(
    *,
    n_images: int,
    image_tokens_each: int,
    text_tokens: int,
    output_tokens: int,
    model_id: str,
) -> dict[str, float | int]:
    prices = MODEL_PRICES_USD_PER_MTOK[model_id]
    input_tokens = n_images * image_tokens_each + text_tokens
    input_usd = input_tokens / 1_000_000 * prices["input"]
    output_usd = output_tokens / 1_000_000 * prices["output"]
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "input_usd": round(input_usd, 4),
        "output_usd": round(output_usd, 4),
        "total_usd": round(input_usd + output_usd, 4),
    }


def image_size(path: Path) -> Optional[tuple[int, int]]:
    try:
        from PIL import Image
    except ImportError:
        return None
    with Image.open(path) as image:
        return int(image.size[0]), int(image.size[1])
