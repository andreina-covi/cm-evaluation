"""Keys are used only on request, and tests cannot reach the network."""

import json
import os
import socket

import pytest

from cm_evaluation.cli import main
from cm_evaluation.models.base import GenerationResult

KEYS = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}


class FakeRunner:
    def __init__(self, calls):
        self.calls = calls

    def generate(self, image_paths, *, system, question, max_new_tokens, do_sample=False):
        self.calls.append(question)
        return GenerationResult(
            text="A", n_images=len(image_paths), max_new_tokens=max_new_tokens
        )


@pytest.fixture
def created(monkeypatch):
    """Replace the factory: records clients created and requests sent."""
    monkeypatch.setenv("CM_EVAL_KEEP_HF_ENV", "1")  # do not leak HF_* to other tests
    log = {"runners": 0, "calls": []}

    def _create(**kwargs):
        log["runners"] += 1
        return FakeRunner(log["calls"])

    monkeypatch.setattr("cm_evaluation.models.factory.create_runner", _create)
    return log


@pytest.fixture
def evaluate_args(tmp_path, tiny_items_json):
    frames = tmp_path / "nav" / "frames"
    frames.mkdir(parents=True)
    for name in ("img_0.png", "img_1.png"):
        (frames / name).write_bytes(b"png")
    return [
        "evaluate",
        "--data-root", str(tmp_path / "data"),
        "--items", str(tiny_items_json),
        "--frames-root", str(tmp_path / "nav"),
    ]


def _api(provider):
    return ["--provider", provider, "--model-id", "m-test"]


def test_network_and_keys_are_unavailable_in_tests() -> None:
    assert not any(os.environ.get(name) for name in KEYS.values())
    with pytest.raises(RuntimeError, match="blocked"):
        socket.create_connection(("127.0.0.1", 9))


@pytest.mark.parametrize("provider", list(KEYS))
def test_evaluate_with_key_but_no_opt_in_sends_nothing(
    provider, created, evaluate_args, monkeypatch, capsys, tmp_path
) -> None:
    monkeypatch.setenv(KEYS[provider], "fake")
    assert main([*evaluate_args, *_api(provider)]) == 2
    err = capsys.readouterr().err
    assert "--allow-paid-api" in err and "2 items (3 images)" in err
    assert created == {"runners": 0, "calls": []}
    assert not list((tmp_path / "data").rglob("config.json"))


@pytest.mark.parametrize("provider", list(KEYS))
def test_smoke_with_key_but_no_opt_in_sends_nothing(
    provider, created, monkeypatch, tmp_path
) -> None:
    monkeypatch.setenv(KEYS[provider], "fake")
    image = tmp_path / "a.png"
    image.write_bytes(b"png")
    args = ["smoke", "--data-root", str(tmp_path), "--images", str(image),
            "--question", "Q", *_api(provider)]
    assert main(args) == 2
    assert created["runners"] == 0
    assert main([*args, "--allow-paid-api"]) == 0
    assert created["calls"] == ["Q"]


def test_opt_in_still_needs_the_key(created, evaluate_args, capsys) -> None:
    assert main([*evaluate_args, *_api("openai"), "--allow-paid-api"]) == 2
    assert "OPENAI_API_KEY is not set" in capsys.readouterr().err
    assert created["runners"] == 0


def test_opt_in_runs_each_item_once(created, evaluate_args, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "fake-secret")
    run_dir = tmp_path / "run"
    args = [*evaluate_args, *_api("openai"), "--allow-paid-api", "--run-dir", str(run_dir)]
    assert main(args) == 0
    assert main(args) == 0
    assert len(created["calls"]) == 2
    for path in run_dir.iterdir():
        assert "fake-secret" not in path.read_text()


def test_local_needs_no_opt_in(created, evaluate_args) -> None:
    assert main(evaluate_args) == 0
    assert len(created["calls"]) == 2


def test_limit_caps_item_ids(created, evaluate_args, tmp_path) -> None:
    ids = tmp_path / "ids.json"
    ids.write_text(json.dumps(["tiny-swm-001", "tiny-ego-001"]))
    assert main([*evaluate_args, "--item-ids", str(ids), "--limit", "1"]) == 0
    assert len(created["calls"]) == 1
    assert "2 steps ago" in created["calls"][0]


def test_bad_selection_creates_no_client(created, evaluate_args, tmp_path) -> None:
    ids = tmp_path / "ids.json"
    ids.write_text(json.dumps(["missing"]))
    for extra in (
        ["--item-ids", str(ids)],
        ["--item-ids", str(tmp_path / "absent.json")],
        ["--item-ids", str(ids), "--per-cell", "1"],
        ["--per-cell", "0"],
        ["--limit", "0"],
        ["--config", str(tmp_path / "absent.yaml")],
    ):
        assert main([*evaluate_args, *extra]) == 2
    assert created["runners"] == 0


def test_resume_with_other_items_is_rejected(created, evaluate_args, tmp_path) -> None:
    ids = tmp_path / "ids.json"
    args = [*evaluate_args, "--item-ids", str(ids), "--run-dir", str(tmp_path / "run")]
    ids.write_text(json.dumps(["tiny-ego-001"]))
    assert main(args) == 0
    before = (tmp_path / "run" / "config.json").read_text()
    ids.write_text(json.dumps(["tiny-swm-001"]))
    assert main(args) == 2
    assert len(created["calls"]) == 1
    assert (tmp_path / "run" / "config.json").read_text() == before


def _without_data_root(args: list[str]) -> list[str]:
    i = args.index("--data-root")
    return args[:i] + args[i + 2 :]


def test_api_runs_with_results_root_only(created, evaluate_args, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "fake")
    results = tmp_path / "api-results"
    args = [*_without_data_root(evaluate_args), "--results-root", str(results),
            *_api("openai"), "--allow-paid-api"]
    assert main(args) == 0
    configs = list(results.rglob("config.json"))
    assert len(configs) == 1
    assert configs[0].parent.parent == results / "openai" / "m-test"
    assert json.loads(configs[0].read_text())["data_root"] is None
    assert not (tmp_path / "data").exists()


def test_api_run_does_not_create_weight_folders(created, evaluate_args, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "fake")
    assert main([*evaluate_args, *_api("openai"), "--allow-paid-api"]) == 0
    assert (tmp_path / "data" / "results").is_dir()
    assert not (tmp_path / "data" / "models").exists()


def test_api_needs_a_results_location(created, evaluate_args, capsys) -> None:
    assert main([*_without_data_root(evaluate_args), *_api("openai")]) == 2
    assert "--data-root or --results-root" in capsys.readouterr().err
    assert created["runners"] == 0


def test_local_needs_data_root(created, evaluate_args, tmp_path, capsys) -> None:
    args = [*_without_data_root(evaluate_args), "--results-root", str(tmp_path / "r")]
    assert main(args) == 2
    assert "Local models need --data-root" in capsys.readouterr().err
    assert created["runners"] == 0


def test_api_smoke_needs_no_paths(created, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "fake")
    image = tmp_path / "a.png"
    image.write_bytes(b"png")
    args = ["smoke", "--images", str(image), "--question", "Q", *_api("openai"),
            "--allow-paid-api"]
    assert main(args) == 0
    assert created["calls"] == ["Q"]
