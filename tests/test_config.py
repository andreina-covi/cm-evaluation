from cm_evaluation.config import normalize_eval_yaml, resolve_experiment_config
import pytest


def test_repo_yaml_resolves_local() -> None:
    cfg = resolve_experiment_config()
    assert cfg.provider == "local"
    assert cfg.backend == "qwen3_vl"
    assert cfg.model_id == "Qwen/Qwen3-VL-8B-Instruct"
    assert cfg.frame_selection == "all"
    assert cfg.max_new_tokens_mcq == 16


def test_legacy_flat_yaml_is_local_qwen() -> None:
    cfg = resolve_experiment_config(
        {
            "model_id": "Qwen/Qwen3-VL-8B-Instruct",
            "dtype": "float16",
            "do_sample": False,
            "max_new_tokens_mcq": 16,
        }
    )
    assert cfg.provider == "local"
    assert cfg.backend == "qwen3_vl"
    assert cfg.model_id == "Qwen/Qwen3-VL-8B-Instruct"
    assert cfg.runner_kwargs["dtype"] == "float16"
    assert cfg.max_new_tokens_mcq == 16
    assert cfg.frame_selection == "all"


def test_cli_overrides_nested_yaml() -> None:
    cfg = resolve_experiment_config(
        {
            "default_provider": "local",
            "providers": {
                "openai": {
                    "backend": "openai",
                    "model_id": "do-not-use",
                    "max_output_tokens_mcq": 1024,
                }
            },
        },
        provider="openai",
        model_id="gpt-test",
    )
    assert cfg.provider == "openai"
    assert cfg.backend == "openai"
    assert cfg.model_id == "gpt-test"
    assert cfg.max_new_tokens_mcq == 1024


def test_openai_requires_model_id() -> None:
    with pytest.raises(ValueError, match="model_id"):
        resolve_experiment_config(
            {"default_provider": "openai", "providers": {"openai": {}}},
            provider="openai",
        )


def test_unknown_frame_selection_rejected() -> None:
    with pytest.raises(ValueError, match="frame_selection"):
        resolve_experiment_config(
            {
                "evaluation": {"frame_selection": "uniform"},
                "providers": {
                    "local": {"model_id": "Qwen/Qwen3-VL-8B-Instruct"},
                },
            }
        )


def test_normalize_detects_legacy() -> None:
    out = normalize_eval_yaml({"model_id": "x", "dtype": "auto"})
    assert "providers" in out
    assert out["providers"]["local"]["model_id"] == "x"


@pytest.mark.parametrize(
    ("provider", "backend"),
    [("local", "openai"), ("local", "anthropic"), ("openai", "anthropic"), ("openai", "qwen3_vl")],
)
def test_backend_must_match_api_provider(provider, backend) -> None:
    with pytest.raises(ValueError, match="does not match"):
        resolve_experiment_config({}, provider=provider, backend=backend, model_id="x")
