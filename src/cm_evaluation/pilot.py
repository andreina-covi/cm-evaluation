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

# construct, question_style, single|seq, template_mode, diagnostic_subset, n
# Multiple choice only. These quotas draw 50 items; PILOT_EXCLUDED_IDS then removes
# two, leaving the 48 of the original pilot (24 concise, 24 verbose). Run
# `select-items` to write the list for the items on a machine.
# Shrinking the quotas instead would change the random draw.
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

PILOT_EXCLUDED_IDS = frozenset(
    {
        "house_000011_egocentric_encoding_404_404_Fridge_2_0_concise",
        "house_000005_egocentric_encoding_recall_relation_612_614_Fridge_2_0_verbose",
    }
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


def select_pilot_items(
    items: Sequence[dict[str, Any]],
    *,
    seed: int = PILOT_SEED,
    quotas: Sequence[tuple[Any, ...]] = PILOT_QUOTAS,
    strict: bool = True,
    shortfalls: Optional[list[str]] = None,
) -> list[dict[str, Any]]:
    """Draw the pilot subset. Same seed and item ids always return the same items.

    With ``strict=False`` a quota with too few items takes all it has, and a
    note is appended to ``shortfalls`` instead of raising.
    """
    ok = [item for item in items if item.get("status") == "ok"]
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for item in ok:
        groups.setdefault(_quota_key(item), []).append(item)
    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    for quota in quotas:
        *key, n = quota
        pool = groups.get(tuple(key), [])
        if len(pool) < int(n):
            if strict:
                raise ValueError(f"Quota {key} needs {n}, found {len(pool)}.")
            if shortfalls is not None:
                shortfalls.append(f"{' / '.join(str(k) for k in key if k)}: wanted {n}, found {len(pool)}")
            n = len(pool)
        if int(n) == 0:
            continue
        selected.extend(_draw(pool, int(n), rng))
    return [item for item in selected if item.get("item_id") not in PILOT_EXCLUDED_IDS]


def selection_manifest(
    items: Sequence[dict[str, Any]],
    *,
    seed: int = PILOT_SEED,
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
    return {
        "seed": seed,
        "n": len(items),
        "item_ids": ids,
        "smoke_item_ids": smoke,
        "include_class4": False,
        "frame_selection": "all",
        "excluded_item_ids": sorted(PILOT_EXCLUDED_IDS),
        "quotas": [
            {
                "construct": row[0],
                "question_style": row[1],
                "input": row[2],
                "template_mode": row[3],
                "diagnostic_subset": row[4],
                "n": row[5],
            }
            for row in PILOT_QUOTAS
        ],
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
