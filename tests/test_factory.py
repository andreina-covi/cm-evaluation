from types import SimpleNamespace

from cm_evaluation.models.factory import BACKENDS, create_runner
import pytest


def test_known_backends() -> None:
    assert "qwen3_vl" in BACKENDS
    assert "openai" in BACKENDS
    assert "anthropic" in BACKENDS


def test_unknown_backend() -> None:
    with pytest.raises(ValueError, match="Unsupported backend"):
        create_runner(provider="local", backend="internvl", model_id="x")


def test_create_runner_dispatches(monkeypatch) -> None:
    created: dict = {}

    class Dummy:
        def __init__(self, model_id, **kwargs):
            created["model_id"] = model_id
            created["kwargs"] = kwargs
            self.model_id = model_id

    monkeypatch.setattr(
        "cm_evaluation.models.factory.import_module",
        lambda name: SimpleNamespace(
            Qwen3VLRunner=Dummy, OpenAIRunner=Dummy, AnthropicRunner=Dummy
        ),
    )
    runner = create_runner(
        provider="openai", model_id="gpt-test", reasoning_effort="low"
    )
    assert runner.model_id == "gpt-test"
    assert created["kwargs"]["reasoning_effort"] == "low"


def test_local_defaults_to_qwen(monkeypatch) -> None:
    class Dummy:
        def __init__(self, model_id, **kwargs):
            self.model_id = model_id
            self.kwargs = kwargs

    monkeypatch.setattr(
        "cm_evaluation.models.factory.import_module",
        lambda name: SimpleNamespace(Qwen3VLRunner=Dummy),
    )
    runner = create_runner(provider="local", model_id="Qwen/Qwen3-VL-8B-Instruct")
    assert runner.model_id.endswith("Qwen3-VL-8B-Instruct")
