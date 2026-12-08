"""Circular evaluation: each multiple-choice item under every rotation of its options.

An item counts as correct only if the model picks the right option in every
rotation (MMBench CircularEval). With n options, guessing passes with probability
(1/n)^n instead of 1/n, and a preference for one letter cannot pass. Rotations are
runtime copies: the stored item is never edited (FREEZE). Rotation 0 keeps the
original ``item_id``, so its records are the ordinary run.
"""

from __future__ import annotations

import copy
from collections import defaultdict
from typing import Any, Iterable, Iterator, Optional


def rotate_item(item: dict[str, Any], shift: int) -> dict[str, Any]:
    """Copy of ``item`` whose option texts move ``shift`` letters back (A gets B's text at 1).

    The answer letter and ``distractor_rationale`` follow their texts.
    ``circular_of`` names the original item and ``circular_shift`` the shift.
    """
    letters = sorted((item.get("options") or {}).keys())
    n = len(letters)
    out = copy.deepcopy(item)
    out["circular_of"] = item.get("item_id")
    out["circular_shift"] = shift % n if n else 0
    if n < 2 or shift % n == 0:
        return out
    s = shift % n
    # New letter j shows the text of old letter (j + s) % n.
    old_for_new = {letters[j]: letters[(j + s) % n] for j in range(n)}
    new_for_old = {old: new for new, old in old_for_new.items()}
    options = item["options"]
    out["options"] = {new: options[old] for new, old in old_for_new.items()}
    if item.get("answer") in new_for_old:
        out["answer"] = new_for_old[item["answer"]]
    rationale = item.get("distractor_rationale") or {}
    out["distractor_rationale"] = {
        new: rationale[old] for new, old in old_for_new.items() if old in rationale
    }
    out["item_id"] = f"{item.get('item_id')}@c{s}"
    return out


def expand_circular(items: Iterable[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    """Every rotation of each multiple-choice item; other items pass through unchanged."""
    for item in items:
        n = len(item.get("options") or {})
        if n < 2:
            yield item
            continue
        for shift in range(n):
            yield rotate_item(item, shift)


def circular_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Per construct and overall: circular accuracy over items with every rotation scored.

    ``accuracy`` is the share of items right in every rotation; ``plain_accuracy``
    uses rotation 0 only and ``mean_rotation_accuracy`` averages all rotations, on
    the same items. ``n_incomplete`` counts items missing a scored rotation.
    """
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        base = rec.get("circular_of")
        score = rec.get("score") or {}
        if base is None or score.get("kind") != "mcq":
            continue
        groups[str(base)].append(rec)
    if not groups:
        return {}

    def _row(rows: list[list[dict[str, Any]]], incomplete: int) -> dict[str, Any]:
        n = len(rows)
        all_ok = sum(1 for g in rows if all(r["score"].get("correct") for r in g))
        plain = sum(
            1 for g in rows for r in g if not r.get("circular_shift") and r["score"].get("correct")
        )
        per_rot = [bool(r["score"].get("correct")) for g in rows for r in g]
        return {
            "n_items": n,
            "n_correct": all_ok,
            "accuracy": (all_ok / n) if n else None,
            "plain_accuracy": (plain / n) if n else None,
            "mean_rotation_accuracy": (sum(per_rot) / len(per_rot)) if per_rot else None,
            "n_incomplete": incomplete,
        }

    by_construct: dict[str, list[list[dict[str, Any]]]] = defaultdict(list)
    incomplete: dict[str, int] = defaultdict(int)
    for rows in groups.values():
        construct = str(rows[0].get("construct"))
        n_opts = len(rows[0].get("options") or {})
        shifts = {r.get("circular_shift") or 0 for r in rows}
        scored = all((r.get("score") or {}).get("correct") is not None for r in rows)
        if len(shifts) < n_opts or not scored:
            incomplete[construct] += 1
            continue
        by_construct[construct].append(rows)
    out: dict[str, Any] = {
        "by_construct": {
            c: _row(by_construct.get(c, []), incomplete.get(c, 0))
            for c in sorted(set(by_construct) | set(incomplete))
        }
    }
    everything = [g for rows in by_construct.values() for g in rows]
    out["overall"] = _row(everything, sum(incomplete.values()))
    return out


def is_rotated_copy(record: dict[str, Any]) -> bool:
    """True for a rotation other than 0 (left out of the ordinary tables)."""
    shift: Optional[int] = record.get("circular_shift")
    return bool(shift)
