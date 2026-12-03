import json
from pathlib import Path

import pytest

from cm_evaluation.items import load_item_file
from cm_evaluation.models.base import GenerationResult
from cm_evaluation.paths import EvalPaths
from cm_evaluation.run import assert_resume_compatible, evaluate_items, load_done_ids


class FakeRunner:
    def generate(self, image_paths, *, system, question, max_new_tokens, do_sample=False):
        return GenerationResult(text="A", n_images=len(list(image_paths)), max_new_tokens=max_new_tokens)


def test_evaluate_loop_resume(tmp_path: Path, tiny_items_json) -> None:
    frames = tmp_path / "frames"
    frames.mkdir()
    (frames / "img_0.png").write_bytes(b"png")
    (frames / "img_1.png").write_bytes(b"png")

    items = [i for i in load_item_file(tiny_items_json) if i["construct"] != "route_knowledge"]
    for item in items:
        item["image_paths"] = [str(frames / Path(p).name) for p in item["image_paths"]]

    paths = EvalPaths(
        data_root=tmp_path,
        hf_home=tmp_path / "hf",
        hf_hub_cache=tmp_path / "hf" / "hub",
        results_root=tmp_path / "results",
        frames_root=tmp_path,
    )
    run_dir = tmp_path / "run"
    records = evaluate_items(
        FakeRunner(),
        items,
        paths=paths,
        run_dir=run_dir,
        max_new_tokens_mcq=16,
        max_new_tokens_nav=128,
    )
    assert len(records) == 2
    assert (run_dir / "summary.json").is_file()
    assert (run_dir / "by_construct.csv").is_file()
    done = load_done_ids(run_dir / "predictions.jsonl")
    assert done == {"tiny-ego-001", "tiny-swm-001"}

    again = evaluate_items(
        FakeRunner(),
        items,
        paths=paths,
        run_dir=run_dir,
        max_new_tokens_mcq=16,
        max_new_tokens_nav=128,
        resume=True,
    )
    assert len(again) == 2
    lines = (run_dir / "predictions.jsonl").read_text().strip().splitlines()
    assert len(lines) == 2


def test_failed_item_is_retried(tmp_path: Path, tiny_items_json) -> None:
    frames = tmp_path / "frames"
    frames.mkdir()
    (frames / "img_0.png").write_bytes(b"png")
    (frames / "img_1.png").write_bytes(b"png")
    items = [i for i in load_item_file(tiny_items_json) if i["construct"] != "route_knowledge"]
    for item in items:
        item["image_paths"] = [str(frames / Path(p).name) for p in item["image_paths"]]
    paths = EvalPaths(
        data_root=tmp_path,
        hf_home=tmp_path / "hf",
        hf_hub_cache=tmp_path / "hf" / "hub",
        results_root=tmp_path / "results",
        frames_root=tmp_path,
    )
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "predictions.jsonl").write_text(
        json.dumps(
            {
                "item_id": "tiny-ego-001",
                "inference_status": "inference_failure",
                "error": "RateLimitError: slow",
                "score": None,
            }
        )
        + "\n"
    )
    records = evaluate_items(
        FakeRunner(),
        items,
        paths=paths,
        run_dir=run_dir,
        max_new_tokens_mcq=16,
        max_new_tokens_nav=128,
        resume=True,
    )
    ego = next(r for r in records if r["item_id"] == "tiny-ego-001")
    assert ego.get("inference_status") == "success"
    assert ego.get("score", {}).get("correct") is True
    lines = (run_dir / "predictions.jsonl").read_text().strip().splitlines()
    assert len(lines) == 3


def test_resume_rejects_model_mismatch() -> None:
    with pytest.raises(ValueError, match="model_id"):
        assert_resume_compatible(
            {"provider": "local", "backend": "qwen3_vl", "model_id": "a"},
            {"provider": "local", "backend": "qwen3_vl", "model_id": "b"},
        )


def test_resume_rejects_different_selection_or_effort() -> None:
    base = {"per_cell": None, "item_ids": ["a"], "runner_kwargs": {"effort": "high"}}
    assert_resume_compatible(base, dict(base))
    assert_resume_compatible({}, base)  # runs older than these keys
    for change in (
        {"item_ids": ["b"]},
        {"item_ids": None},
        {"per_cell": 2},
        {"runner_kwargs": {"effort": "low"}},
    ):
        with pytest.raises(ValueError, match="mismatch"):
            assert_resume_compatible(base, {**base, **change})
