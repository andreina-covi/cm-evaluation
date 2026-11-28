"""[CODE] deterministic scorers. An LLM must never judge correctness."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Optional

from cm_benchmark.evaluation.score import (
    score_route_knowledge,
    score_survey_based_route_planning,
)

try:
    from cm_benchmark.evaluation.score import score_mcq as bench_score_mcq
except ImportError:  # older cm-benchmark wheels omit letter scoring
    bench_score_mcq = None  # type: ignore[assignment]

from cm_evaluation.protocol import ACTION_VOCAB, is_free_action, is_mcq, item_extra

_LETTER = re.compile(r"\b([A-D])\b", re.IGNORECASE)
_LETTER_LINE = re.compile(r"^\s*([A-D])(?:\s*[.)]|:|\s|$)", re.IGNORECASE | re.MULTILINE)
NAV_ACTIONS = ACTION_VOCAB
_ACTION_RE = re.compile(
    r"(move_ahead|rotate_left|rotate_right|move_back|moveahead|rotateleft|rotateright|moveback)",
    re.IGNORECASE,
)


def parse_mcq_letter(raw: str) -> Optional[str]:
    """Extract a single A–D choice from a model reply."""
    if not raw or not str(raw).strip():
        return None
    text = str(raw).strip()
    first_line = text.splitlines()[0].strip()
    match = _LETTER_LINE.search(first_line) or _LETTER_LINE.search(text)
    if match:
        return match.group(1).upper()
    letters = _LETTER.findall(text)
    if len(set(letter.upper() for letter in letters)) == 1:
        return letters[0].upper()
    if letters:
        return letters[0].upper()
    return None


def parse_nav_actions(raw: str) -> list[str]:
    found: list[str] = []
    for match in _ACTION_RE.findall(raw or ""):
        key = match.lower().replace(" ", "")
        mapping = {
            "moveahead": "move_ahead",
            "rotateleft": "rotate_left",
            "rotateright": "rotate_right",
            "moveback": "move_back",
        }
        found.append(mapping.get(key, key if key in NAV_ACTIONS else key))
    return found


def _letter_score(item: dict[str, Any], predicted: Optional[str]) -> dict[str, Any]:
    if bench_score_mcq is not None:
        return bench_score_mcq(item, predicted)
    gold = str(item.get("answer") or "").strip().upper()
    key = str(predicted or "").strip().upper()
    options = item.get("options") or {}
    if key not in options:
        return {"correct": False, "chosen_mode": None}
    return {
        "correct": bool(gold) and key == gold,
        "chosen_mode": (item.get("distractor_rationale") or {}).get(key),
    }


def score_mcq(item: dict[str, Any], raw: str) -> dict[str, Any]:
    gold = str(item.get("answer") or "").strip().upper()
    predicted = parse_mcq_letter(raw)
    bench = _letter_score(item, predicted)
    parse_ok = predicted is not None
    return {
        "kind": "mcq",
        "gold": gold or None,
        "predicted": predicted,
        "correct": bool(bench.get("correct")),
        "parse_ok": parse_ok,
        "chosen_mode": bench.get("chosen_mode"),
        "raw": raw,
    }


def resolve_nav_graph_path(
    item: dict[str, Any], *, frames_root: Optional[Path] = None
) -> Optional[Path]:
    extra = item_extra(item)
    raw = extra.get("nav_graph_path") or item.get("nav_graph_path")
    if not raw:
        return None
    path = Path(str(raw)).expanduser()
    candidates = [path]
    if frames_root is not None and not path.is_absolute():
        candidates.append(Path(frames_root) / path)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


def score_free_action(
    item: dict[str, Any],
    raw: str,
    *,
    frames_root: Optional[Path] = None,
) -> dict[str, Any]:
    actions = parse_nav_actions(raw)
    result: dict[str, Any] = {
        "kind": "nav_sequence",
        "gold": item.get("answer"),
        "predicted": actions,
        "correct": None,
        "parse_ok": bool(actions),
        "raw": raw,
    }
    graph_path = resolve_nav_graph_path(item, frames_root=frames_root)
    if not graph_path:
        result["note"] = (
            "Class-4 free-action replay needs context.nav_graph_path; "
            "stored raw + parsed actions only."
        )
        return result
    episode = {"nav_graph_path": str(graph_path)}
    construct = item.get("construct")
    scorer = (
        score_survey_based_route_planning
        if construct == "survey_based_route_planning"
        else score_route_knowledge
    )
    try:
        try:
            replay = scorer(item, None, actions, episode=episode)
        except TypeError:
            replay = scorer(item, None, actions)
    except Exception as exc:
        result["note"] = f"Nav-graph replay failed: {type(exc).__name__}: {exc}"
        return result
    result.update(
        {
            "success": replay.get("success"),
            "spl": replay.get("spl") or replay.get("efficiency") or replay.get("route_efficiency"),
            "ndtw": replay.get("ndtw"),
            "sdtw": replay.get("sdtw"),
            "validity": replay.get("validity"),
            "replay": replay,
        }
    )
    return result


def score_item(
    item: dict[str, Any],
    raw: str,
    *,
    frames_root: Optional[Path] = None,
) -> dict[str, Any]:
    if is_mcq(item):
        return score_mcq(item, raw)
    if is_free_action(item):
        return score_free_action(item, raw, frames_root=frames_root)
    actions = parse_nav_actions(raw)
    return {
        "kind": "nav_sequence",
        "gold": item.get("answer"),
        "predicted": actions,
        "correct": None,
        "parse_ok": bool(actions),
        "raw": raw,
        "note": "Unrecognized non-MCQ item; stored raw + parsed actions only.",
    }
