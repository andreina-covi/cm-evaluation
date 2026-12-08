"""Resume-safe evaluation loop: items → sequential images → predictions JSONL."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

from cm_evaluation.frames import select_frames
from cm_evaluation.items import item_frame_budgets, resolve_image_path
from cm_evaluation.models.base import InferenceError, UnsupportedInputError
from cm_evaluation.paths import EvalPaths
from cm_evaluation.protocol import CLASS_OF, format_user_text, is_mcq, item_extra, wrap_item_for_eval
from cm_evaluation.scoring import score_item
from cm_evaluation.stats import summarize


def _now_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def new_run_dir(results_root: Path, model_slug: str, provider: str | None = None) -> Path:
    parts = [results_root]
    if provider:
        parts.append(provider)
    parts.append(model_slug)
    path = Path(*parts) / f"run_{_now_stamp()}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def is_complete_record(record: dict[str, Any]) -> bool:
    status = record.get("inference_status")
    if status in {"inference_failure", "unsupported_input"}:
        return False
    if status == "success":
        return True
    if record.get("error"):
        return False
    return record.get("score") is not None


def load_done_ids(predictions_path: Path) -> set[str]:
    done: set[str] = set()
    if not predictions_path.is_file():
        return done
    with predictions_path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            item_id = rec.get("item_id")
            if item_id and is_complete_record(rec):
                done.add(item_id)
    return done


def collapse_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Last record per item_id wins so retries do not double-count metrics."""
    by_id: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    anonymous: list[dict[str, Any]] = []
    for rec in records:
        item_id = rec.get("item_id")
        if not item_id:
            anonymous.append(rec)
            continue
        if item_id not in by_id:
            order.append(item_id)
        by_id[item_id] = rec
    return [by_id[item_id] for item_id in order] + anonymous


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(record, default=str) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_summary(run_dir: Path, records: list[dict[str, Any]], extra: Optional[dict] = None) -> dict[str, Any]:
    summary = summarize(collapse_records(records))
    if extra:
        summary = {**extra, **summary}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    _write_accuracy_table(
        run_dir / "by_construct.csv",
        "construct",
        summary.get("by_construct") or {},
    )
    _write_accuracy_table(
        run_dir / "by_construct_x_n_frames.csv",
        "construct_x_n_frames",
        summary.get("by_construct_x_n_frames") or {},
    )
    return summary


def _write_accuracy_table(path: Path, key_name: str, rows: dict[str, Any]) -> None:
    lines = [f"{key_name},n,n_scored,n_correct,accuracy,n_parse_fail"]
    for name, row in rows.items():
        acc = row.get("accuracy")
        acc_s = "" if acc is None else f"{acc:.4f}"
        lines.append(
            f"{name},{row.get('n', 0)},{row.get('n_scored', 0)},"
            f"{row.get('n_correct', 0)},{acc_s},{row.get('n_parse_fail', 0)}"
        )
    path.write_text("\n".join(lines) + "\n")


def resolve_item_images(item: dict[str, Any], paths: EvalPaths) -> list[Path]:
    resolved = []
    for raw in item.get("image_paths") or []:
        resolved.append(resolve_image_path(raw, frames_root=paths.frames_root))
    if not resolved:
        raise FileNotFoundError(f"item {item.get('item_id')} has no image_paths")
    return resolved


def assert_resume_compatible(existing: dict[str, Any], current: dict[str, Any]) -> None:
    def _reject(key: str, old: Any, new: Any) -> None:
        raise ValueError(
            f"Run directory config mismatch for {key}: {old!r} vs {new!r}. "
            "Use a new --run-dir or pass matching flags."
        )

    for key in ("provider", "backend", "model_id", "frame_budget"):
        old = existing.get(key)
        new = current.get(key)
        if old is not None and new is not None and old != new:
            _reject(key, old, new)
    # None means "not used" here, so it must match too. Older runs lack the keys.
    for key in ("per_cell", "item_ids"):
        if key in existing and existing[key] != current.get(key):
            if key == "item_ids":
                raise ValueError(
                    "Run directory config mismatch for item_ids: the selected items "
                    "differ. Use a new --run-dir or the same --item-ids list."
                )
            _reject(key, existing[key], current.get(key))
    if "runner_kwargs" in existing and "runner_kwargs" in current:
        old_kwargs = existing["runner_kwargs"] or {}
        new_kwargs = current["runner_kwargs"] or {}
        for key in ("thinking", "effort", "reasoning_effort"):
            if old_kwargs.get(key) != new_kwargs.get(key):
                _reject(key, old_kwargs.get(key), new_kwargs.get(key))


def evaluate_items(
    runner,
    items: Iterable[dict[str, Any]],
    *,
    paths: EvalPaths,
    run_dir: Path,
    max_new_tokens_mcq: int,
    max_new_tokens_nav: int,
    do_sample: bool = False,
    resume: bool = True,
    experiment: Optional[dict[str, Any]] = None,
    frame_selection: str = "all",
    max_frames: Optional[int] = None,
) -> list[dict[str, Any]]:
    predictions_path = run_dir / "predictions.jsonl"
    done = load_done_ids(predictions_path) if resume else set()
    experiment = experiment or {}
    for item in items:
        item_id = item.get("item_id") or ""
        if item_id and item_id in done:
            continue
        construct = item.get("construct")
        record: dict[str, Any] = {
            "item_id": item_id,
            "construct": construct,
            "class": item.get("class") or CLASS_OF.get(construct or "", None),
            "frame_of_reference": item.get("frame_of_reference"),
            "scene_id": item.get("scene_id"),
            "question_style": item.get("question_style"),
            "gold": item.get("answer"),
            "options": item.get("options") or {},
            "distractor_rationale": item.get("distractor_rationale") or {},
            "item_context": item_extra(item),
            "frame_budgets": item_frame_budgets(item),
            "frame_group_id": item.get("frame_group_id")
            or item_extra(item).get("frame_group_id"),
            "n_frames": len(item.get("image_paths") or []),
            "provider": experiment.get("provider") or getattr(runner, "provider", None),
            "backend": experiment.get("backend") or getattr(runner, "backend", None),
            "model_id": experiment.get("model_id") or getattr(runner, "model_id", None),
            "frame_selection": frame_selection,
        }
        if item.get("circular_of") is not None:
            record["circular_of"] = item["circular_of"]
            record["circular_shift"] = item.get("circular_shift", 0)
        try:
            requested = resolve_item_images(item, paths)
            images = select_frames(
                requested, strategy=frame_selection, max_frames=max_frames
            )
            bundle = wrap_item_for_eval(item)
            question = format_user_text(item)
            max_tokens = max_new_tokens_mcq if is_mcq(item) else max_new_tokens_nav
            result = runner.generate(
                images,
                system=bundle["system"],
                question=question,
                max_new_tokens=max_tokens,
                do_sample=do_sample,
            )
            score = score_item(item, result.text, frames_root=paths.frames_root)
            finish = result.finish_reason
            truncated = bool(finish) and str(finish).lower() in {
                "length",
                "max_tokens",
                "max_output_tokens",
                "incomplete",
            }
            record.update(
                {
                    "inference_status": "truncated" if truncated else "success",
                    "n_images_requested": len(requested),
                    "n_images": result.n_images,
                    "image_paths": [str(p) for p in images],
                    "max_new_tokens": result.max_new_tokens,
                    "input_tokens": result.input_tokens,
                    "output_tokens": result.output_tokens,
                    "reasoning_tokens": result.reasoning_tokens,
                    "latency_seconds": result.latency_seconds,
                    "finish_reason": finish,
                    "request_id": result.request_id,
                    "score": score,
                }
            )
        except UnsupportedInputError as exc:
            record["inference_status"] = "unsupported_input"
            record["error"] = f"{type(exc).__name__}: {exc}"
            record["score"] = None
        except Exception as exc:
            status = "inference_failure"
            if isinstance(exc, InferenceError):
                status = "inference_failure"
            record["inference_status"] = status
            record["error"] = f"{type(exc).__name__}: {exc}"
            record["score"] = None
        append_jsonl(predictions_path, record)
        if item_id and is_complete_record(record):
            done.add(item_id)
    records = collapse_records(read_jsonl(predictions_path))
    write_summary(
        run_dir,
        records,
        extra={"run_dir": str(run_dir), "predictions": str(predictions_path)},
    )
    return records
