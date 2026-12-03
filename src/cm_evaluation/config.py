"""Resolve eval.yaml + CLI overrides into a validated experiment config."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from cm_evaluation.paths import load_eval_config

PROVIDERS = ("local", "openai", "anthropic")
DEFAULT_BACKEND = {
    "local": "qwen3_vl",
    "openai": "openai",
    "anthropic": "anthropic",
}
DEFAULT_MODEL_ID = {
    "local": "Qwen/Qwen3-VL-8B-Instruct",
    "openai": None,
    "anthropic": None,
}
API_KEY_ENV = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
}
BACKEND_KWARGS = {
    "qwen3_vl": (
        "dtype",
        "device_map",
        "attn_implementation",
        "local_files_only",
        "local_dir",
    ),
    "openai": ("reasoning_effort", "timeout"),
    "anthropic": ("thinking", "effort", "timeout"),
}


@dataclass
class ExperimentConfig:
    provider: str
    backend: str
    model_id: str
    runner_kwargs: dict[str, Any] = field(default_factory=dict)
    do_sample: bool = False
    max_new_tokens_mcq: int = 16
    max_new_tokens_nav: int = 128
    max_new_tokens_smoke: int = 128
    frame_selection: str = "all"
    max_frames: Optional[int] = None
    min_free_gb: Optional[float] = 25.0
    approx_vram_gb: Optional[float] = 20.0

    def public_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["runner_kwargs"] = {
            key: value
            for key, value in self.runner_kwargs.items()
            if key not in {"api_key", "api_keys"}
        }
        return payload


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _pick(*values: Any, default: Any = None) -> Any:
    for value in values:
        if value is not None:
            return value
    return default


def _int(value: Any, default: int) -> int:
    if value is None:
        return default
    return int(value)


def _legacy_as_local(raw: dict[str, Any]) -> dict[str, Any]:
    local = {
        key: raw[key]
        for key in (
            "model_id",
            "dtype",
            "device_map",
            "attn_implementation",
            "do_sample",
            "max_new_tokens_mcq",
            "max_new_tokens_nav",
            "max_new_tokens_smoke",
        )
        if key in raw
    }
    return {
        "default_provider": "local",
        "min_free_gb": raw.get("min_free_gb"),
        "approx_vram_gb": raw.get("approx_vram_gb"),
        "evaluation": {"frame_selection": "all", "max_frames": None},
        "providers": {"local": local},
    }


def normalize_eval_yaml(raw: dict[str, Any]) -> dict[str, Any]:
    if not raw:
        return _legacy_as_local({})
    if "providers" in raw:
        return raw
    if "model_id" in raw or "dtype" in raw:
        return _legacy_as_local(raw)
    return raw


def resolve_experiment_config(
    raw: Optional[dict[str, Any]] = None,
    *,
    provider: Optional[str] = None,
    backend: Optional[str] = None,
    model_id: Optional[str] = None,
    local_files_only: Optional[bool] = None,
    repo_root: Optional[Path] = None,
) -> ExperimentConfig:
    data = normalize_eval_yaml(raw if raw is not None else load_eval_config(repo_root))
    providers = _as_dict(data.get("providers"))
    chosen = provider or data.get("default_provider") or "local"
    if chosen not in PROVIDERS:
        raise ValueError(f"Unknown provider {chosen!r}. Expected one of {PROVIDERS}.")
    block = _as_dict(providers.get(chosen))
    resolved_backend = backend or block.get("backend") or DEFAULT_BACKEND[chosen]
    resolved_model = model_id or block.get("model_id") or DEFAULT_MODEL_ID.get(chosen)
    if not resolved_model:
        raise ValueError(
            f"model_id is required for provider {chosen!r}. "
            "Pass --model-id or set it under providers in configs/eval.yaml."
        )
    evaluation = _as_dict(data.get("evaluation"))
    kwargs: dict[str, Any] = {}
    for key in BACKEND_KWARGS.get(resolved_backend, ()):
        if key == "local_files_only":
            continue
        if key in block and block[key] is not None:
            kwargs[key] = block[key]
    if resolved_backend == "qwen3_vl" and local_files_only is not None:
        kwargs["local_files_only"] = bool(local_files_only)

    cfg = ExperimentConfig(
        provider=chosen,
        backend=str(resolved_backend),
        model_id=str(resolved_model),
        runner_kwargs=kwargs,
        do_sample=bool(_pick(block.get("do_sample"), data.get("do_sample"), default=False)),
        max_new_tokens_mcq=_int(
            _pick(
                block.get("max_new_tokens_mcq"),
                block.get("max_output_tokens_mcq"),
                block.get("max_tokens_mcq"),
                data.get("max_new_tokens_mcq"),
            ),
            16 if chosen == "local" else 1024,
        ),
        max_new_tokens_nav=_int(
            _pick(
                block.get("max_new_tokens_nav"),
                block.get("max_output_tokens_nav"),
                block.get("max_tokens_nav"),
                data.get("max_new_tokens_nav"),
            ),
            128 if chosen == "local" else 2048,
        ),
        max_new_tokens_smoke=_int(
            _pick(block.get("max_new_tokens_smoke"), data.get("max_new_tokens_smoke")),
            128 if chosen == "local" else 1024,
        ),
        frame_selection=str(evaluation.get("frame_selection") or "all"),
        max_frames=evaluation.get("max_frames"),
        min_free_gb=_pick(data.get("min_free_gb"), block.get("min_free_gb"), default=25.0),
        approx_vram_gb=_pick(
            data.get("approx_vram_gb"), block.get("approx_vram_gb"), default=20.0
        ),
    )
    validate_experiment_config(cfg, require_api_keys=False)
    return cfg


def validate_experiment_config(
    cfg: ExperimentConfig, *, require_api_keys: bool = True
) -> None:
    if cfg.provider not in PROVIDERS:
        raise ValueError(f"Unknown provider {cfg.provider!r}.")
    # A mismatched pair would build an API client while skipping that API's checks.
    for api in API_KEY_ENV:
        if (cfg.provider == api) != (cfg.backend == api):
            raise ValueError(
                f"Backend {cfg.backend!r} does not match provider {cfg.provider!r}."
            )
    if cfg.frame_selection != "all":
        raise ValueError(
            f"Unsupported frame_selection {cfg.frame_selection!r}; only 'all' is enabled."
        )
    if cfg.max_frames is not None and int(cfg.max_frames) < 1:
        raise ValueError("max_frames must be null or >= 1.")
    thinking = cfg.runner_kwargs.get("thinking")
    if isinstance(thinking, dict):
        budget = thinking.get("budget_tokens")
        if budget is not None and int(budget) >= cfg.max_new_tokens_nav:
            raise ValueError(
                "anthropic thinking.budget_tokens must be smaller than max_tokens_nav."
            )
    if not require_api_keys:
        return
    env_name = API_KEY_ENV.get(cfg.provider)
    if env_name and not os.environ.get(env_name):
        raise ValueError(f"{env_name} is not set.")


def model_slug(model_id: str) -> str:
    return model_id.split("/")[-1].lower()
