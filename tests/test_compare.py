import json
from pathlib import Path

from cm_evaluation.compare import frame_bin, select_runs, table, wilson
from cm_evaluation.visualize import load_run, visualize


def _rec(model: str, construct: str, correct: bool, *, n_options: int = 4, n_frames: int = 3) -> dict:
    options = {k: k for k in "ABCD"[:n_options]}
    return {
        "item_id": f"{construct}_{n_frames}_{correct}",
        "model_id": model,
        "construct": construct,
        "class": 1,
        "question_style": "concise",
        "n_frames": n_frames,
        "options": options,
        "score": {
            "kind": "mcq",
            "gold": "A",
            "predicted": "A" if correct else "B",
            "correct": correct,
            "parse_ok": True,
            "chosen_mode": "correct" if correct else "orthogonal_direction",
        },
    }


def _write(folder: Path, model: str, records: list[dict]) -> Path:
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps({"model_id": model}))
    (folder / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    return folder


def test_wilson_bounds() -> None:
    lo, hi = wilson(4, 8)
    assert 0.2 < lo < 0.5 < hi < 0.8
    assert wilson(8, 8)[1] == 1.0


def test_frame_bin() -> None:
    assert frame_bin(1) == "1"
    assert frame_bin(4) == "2-4"
    assert frame_bin(32) == "17-32"
    assert frame_bin(None) == "unknown"


def test_select_runs_drops_empty_and_keeps_latest(tmp_path: Path, capsys) -> None:
    ok = [_rec("m1", "egocentric_encoding", True)]
    failed = [{"model_id": "m1", "construct": "egocentric_encoding", "error": "boom"}]
    runs = [
        load_run(_write(tmp_path / "m1" / "run_1", "m1", ok)),
        load_run(_write(tmp_path / "m1" / "run_2", "m1", ok)),
        load_run(_write(tmp_path / "m1" / "run_3", "m1", failed)),
    ]
    chosen = select_runs(runs)
    assert [r["dir"].name for r in chosen] == ["run_2"]
    assert chosen[0]["model"] == "m1"
    assert "run_3" in capsys.readouterr().err
    assert len(select_runs(runs, all_runs=True)) == 2


def test_table_chance_follows_option_count(tmp_path: Path) -> None:
    records = [
        _rec("m1", "egocentric_encoding", True, n_options=3),
        _rec("m1", "egocentric_encoding", False, n_options=3),
        _rec("m1", "route_knowledge", True),
    ]
    run = load_run(_write(tmp_path / "run_1", "m1", records))
    data = table(select_runs([run]), "construct")["m1"]
    assert data["egocentric_encoding"]["accuracy"] == 0.5
    assert abs(data["egocentric_encoding"]["chance"] - 1 / 3) < 1e-9
    assert data["route_knowledge"]["chance"] == 0.25


def test_visualize_compares_models(tmp_path: Path) -> None:
    for model, hits in (("m1", (True, True, False)), ("m2", (True, False, False))):
        records = [
            _rec(model, construct, hit, n_frames=n)
            for construct in ("egocentric_encoding", "route_knowledge")
            for hit, n in zip(hits, (1, 6, 20))
        ]
        _write(tmp_path / "results" / model / "run_1", model, records)
    out = tmp_path / "figs"
    written = visualize([tmp_path / "results"], out)
    names = {p.name for p in written}
    for expected in (
        "compare_overall.png",
        "compare_by_construct.png",
        "compare_heatmap_construct.png",
        "compare_by_construct_x_frames.png",
        "compare_error_modes.png",
        "comparison_by_construct.csv",
    ):
        assert expected in names
    assert (out / "per_model" / "m1" / "accuracy_by_construct.png").is_file()
    rows = (out / "comparison_by_construct.csv").read_text().splitlines()
    assert rows[0].startswith("model,construct,n,n_correct,accuracy")
    assert len(rows) == 1 + 2 * 2
