"""Per-construct (and FoR) summaries. No LLM involved.

Construct-specific breakdowns (SWM templates, rotation bins, class-4 route MCQ,
distractor modes, free-action replay) are computed with
``cm_benchmark.evaluation.score`` when that module is available.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Optional


def _key(record: dict[str, Any], *fields: str) -> str:
    parts = [str(record.get(field) or "unknown") for field in fields]
    return " × ".join(parts)


def natural_key(name: str) -> list[tuple[int, int, str]]:
    """Sort embedded numbers by value, so ``x × 2`` precedes ``x × 11``."""
    return [
        (0, int(part), "") if part.isdigit() else (1, 0, part)
        for part in re.split(r"([0-9]+)", name)
        if part
    ]


def _item_from_record(record: dict[str, Any]) -> dict[str, Any]:
    ctx = dict(record.get("item_context") or {})
    return {
        "item_id": record.get("item_id"),
        "construct": record.get("construct"),
        "options": record.get("options") or {},
        "answer": record.get("gold"),
        "question_style": record.get("question_style"),
        "distractor_rationale": record.get("distractor_rationale") or {},
        "context": ctx,
        "frame_budgets": record.get("frame_budgets"),
        "frame_group_id": record.get("frame_group_id"),
    }


def _choices_and_replay(
    records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Optional[str]], dict[str, dict[str, Any]]]:
    items: list[dict[str, Any]] = []
    choices: dict[str, Optional[str]] = {}
    replay: dict[str, dict[str, Any]] = {}
    for record in records:
        item_id = record.get("item_id")
        score = record.get("score") or {}
        if not item_id or not score:
            continue
        items.append(_item_from_record(record))
        if score.get("kind") == "mcq":
            choices[item_id] = score.get("predicted")
        elif score.get("kind") == "nav_sequence":
            replay[item_id] = score
    return items, choices, replay


def _free_action_descriptives(rows: list[dict[str, Any]]) -> dict[str, Any]:
    buckets: dict[str, dict[str, Any]] = {}
    for record in rows:
        score = record.get("score") or {}
        if score.get("success") is None:
            continue
        name = str(record.get("construct") or "unknown")
        row = buckets.setdefault(name, {"n": 0, "n_success": 0, "spl": [], "sdtw": []})
        row["n"] += 1
        row["n_success"] += int(bool(score.get("success")))
        if score.get("spl") is not None:
            row["spl"].append(float(score["spl"]))
        if score.get("sdtw") is not None:
            row["sdtw"].append(float(score["sdtw"]))
    out: dict[str, Any] = {}
    for name, row in sorted(buckets.items()):
        spl, sdtw = row.pop("spl"), row.pop("sdtw")
        out[name] = {
            "n": row["n"],
            "n_success": row["n_success"],
            "success_rate": (row["n_success"] / row["n"]) if row["n"] else None,
            "mean_spl": (sum(spl) / len(spl)) if spl else None,
            "mean_sdtw": (sum(sdtw) / len(sdtw)) if sdtw else None,
        }
    return out


def _benchmark_breakdowns(records: list[dict[str, Any]]) -> dict[str, Any]:
    try:
        from cm_benchmark.evaluation.score import (
            distractor_choice_rates,
            free_action_descriptives,
            route_mc_metrics,
            rotation_metrics,
            swm_metrics,
        )
    except ImportError:
        return {}
    try:
        from cm_benchmark.evaluation.score import tier_metrics
    except ImportError:
        tier_metrics = None
    items, choices, replay = _choices_and_replay(records)
    extra: dict[str, Any] = {}
    if items and choices:
        extra["distractors"] = distractor_choice_rates(items, choices)
        extra["route_mc"] = route_mc_metrics(items, choices)
        extra["rotation"] = rotation_metrics(items, choices)
        extra["swm"] = swm_metrics(items, choices)
        if tier_metrics is not None:
            try:
                extra["difficulty"] = tier_metrics(items, choices)
            except (OSError, KeyError):
                pass  # old items and no generation.yaml on this machine: no tiers
    if items and replay:
        extra["free_action"] = free_action_descriptives(items, replay)
    return extra


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    """``records`` are prediction dicts with item metadata + a ``score`` block.

    In a circular run, the ordinary tables use rotation 0 only (each item once)
    and ``circular`` adds the every-rotation accuracy.
    """
    from cm_evaluation.circular import circular_metrics, is_rotated_copy

    all_records = records
    records = [r for r in records if not is_rotated_copy(r)]
    mcq = [r for r in records if (r.get("score") or {}).get("kind") == "mcq"]
    nav = [r for r in records if (r.get("score") or {}).get("kind") == "nav_sequence"]
    errors = [
        r
        for r in records
        if r.get("error")
        or r.get("inference_status") in {"inference_failure", "unsupported_input"}
    ]

    def _group(rows: list[dict[str, Any]], *fields: str) -> dict[str, Any]:
        buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            buckets[_key(row, *fields)].append(row)
        out: dict[str, Any] = {}
        for name, group in sorted(buckets.items(), key=lambda kv: natural_key(kv[0])):
            scored = [g for g in group if g.get("score", {}).get("correct") is not None]
            n_correct = sum(1 for g in scored if g["score"]["correct"])
            n_parse_fail = sum(1 for g in group if g.get("score") and not g["score"].get("parse_ok"))
            out[name] = {
                "n": len(group),
                "n_scored": len(scored),
                "n_correct": n_correct,
                "accuracy": (n_correct / len(scored)) if scored else None,
                "n_parse_fail": n_parse_fail,
            }
        return out

    n_correct = sum(1 for r in mcq if r.get("score", {}).get("correct"))
    summary: dict[str, Any] = {
        "n_records": len(records),
        "n_errors": len(errors),
        "n_mcq": len(mcq),
        "n_nav": len(nav),
        "n_mcq_correct": n_correct,
        "overall_mcq_accuracy": (n_correct / len(mcq)) if mcq else None,
        "by_construct": _group(mcq, "construct"),
        "by_construct_x_n_frames": _group(mcq, "construct", "n_frames"),
        "by_construct_x_frame_of_reference": _group(mcq, "construct", "frame_of_reference"),
        "by_class": _group(mcq, "class"),
        "by_question_style": _group(mcq, "question_style"),
        "nav_by_construct": _group(nav, "construct"),
        "free_action": _free_action_descriptives(nav),
    }
    summary.update(_benchmark_breakdowns(records))
    circular = circular_metrics(all_records)
    if circular:
        summary["circular"] = circular
    return summary
