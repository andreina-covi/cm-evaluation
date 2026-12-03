from cm_evaluation.cli import build_parser
import pytest


def test_data_root_required() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["print-paths"])
    assert exc.value.code == 2


def test_evaluate_requires_items() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["evaluate", "--data-root", "/tmp/eval"])
    assert exc.value.code == 2


def test_evaluate_parses_items_path(tmp_path) -> None:
    parser = build_parser()
    items = tmp_path / "items"
    ns = parser.parse_args(
        [
            "evaluate",
            "--data-root",
            str(tmp_path),
            "--items",
            str(items),
            "--frames-root",
            str(tmp_path / "nav"),
        ]
    )
    assert ns.items == [items]


def test_evaluate_items_missing_value() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(
            ["evaluate", "--data-root", "/tmp/eval", "--items", "--frames-root", "/tmp/nav"]
        )
    assert exc.value.code == 2


def test_evaluate_parses_space_separated_constructs(tmp_path) -> None:
    parser = build_parser()
    ns = parser.parse_args(
        [
            "evaluate",
            "--data-root",
            str(tmp_path),
            "--items",
            str(tmp_path / "items"),
            "--constructs",
            "egocentric_encoding",
            "invisible_displacement",
            "--limit",
            "40",
        ]
    )
    assert ns.constructs == ["egocentric_encoding", "invisible_displacement"]
    from cm_evaluation.cli import parse_constructs

    assert parse_constructs(ns.constructs) == {
        "egocentric_encoding",
        "invisible_displacement",
    }


def test_evaluate_parses_provider_and_model(tmp_path) -> None:
    parser = build_parser()
    ns = parser.parse_args(
        [
            "evaluate",
            "--data-root",
            str(tmp_path),
            "--items",
            str(tmp_path / "items"),
            "--provider",
            "openai",
            "--model-id",
            "gpt-test",
        ]
    )
    assert ns.provider == "openai"
    assert ns.model_id == "gpt-test"
    assert ns.backend is None


def test_evaluate_parses_per_cell(tmp_path) -> None:
    parser = build_parser()
    ns = parser.parse_args(
        [
            "evaluate",
            "--data-root",
            str(tmp_path),
            "--items",
            str(tmp_path / "items"),
            "--per-cell",
            "2",
        ]
    )
    assert ns.per_cell == 2
    assert ns.limit is None


def test_evaluate_parses_config_and_item_ids(tmp_path) -> None:
    parser = build_parser()
    config = tmp_path / "pilot.yaml"
    ids = tmp_path / "ids.json"
    ns = parser.parse_args(
        [
            "evaluate",
            "--data-root",
            str(tmp_path),
            "--items",
            str(tmp_path / "items"),
            "--config",
            str(config),
            "--item-ids",
            str(ids),
            "--include-class4",
        ]
    )
    assert ns.config == config
    assert ns.item_ids == ids
    assert ns.include_class4 is True


def test_evaluate_parses_frame_budget(tmp_path) -> None:
    parser = build_parser()
    ns = parser.parse_args(
        [
            "evaluate",
            "--data-root",
            str(tmp_path),
            "--items",
            str(tmp_path / "items"),
            "--frame-budget",
            "16",
        ]
    )
    assert ns.frame_budget == 16


def test_print_paths_parses(tmp_path) -> None:
    parser = build_parser()
    ns = parser.parse_args(
        ["print-paths", "--data-root", str(tmp_path), "--frames-root", str(tmp_path / "nav")]
    )
    assert ns.data_root == tmp_path
    assert ns.frames_root == tmp_path / "nav"
