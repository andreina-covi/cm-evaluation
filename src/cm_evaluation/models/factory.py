"""Create a ModelRunner from provider/backend without importing unused SDKs."""

from __future__ import annotations

from importlib import import_module
from typing import Any

from cm_evaluation.config import DEFAULT_BACKEND
from cm_evaluation.models.base import ModelRunner

BACKENDS = {
    "qwen3_vl": ("cm_evaluation.models.qwen3_vl", "Qwen3VLRunner"),
    "openai": ("cm_evaluation.models.openai", "OpenAIRunner"),
    "anthropic": ("cm_evaluation.models.anthropic", "AnthropicRunner"),
}


def register_backend(name: str, module: str, class_name: str) -> None:
    BACKENDS[name] = (module, class_name)


def create_runner(
    *,
    provider: str,
    model_id: str,
    backend: str | None = None,
    **kwargs: Any,
) -> ModelRunner:
    resolved = backend or DEFAULT_BACKEND.get(provider)
    if resolved is None or resolved not in BACKENDS:
        known = ", ".join(sorted(BACKENDS))
        raise ValueError(
            f"Unsupported backend {resolved!r} for provider {provider!r}. "
            f"Known backends: {known}."
        )
    module_name, class_name = BACKENDS[resolved]
    try:
        module = import_module(module_name)
    except ImportError as exc:
        extra = {
            "qwen3_vl": 'pip install -e ".[local]"',
            "openai": 'pip install -e ".[openai]"',
            "anthropic": 'pip install -e ".[anthropic]"',
        }.get(resolved, "install the matching extra")
        raise ImportError(
            f"Backend {resolved!r} is not available ({exc}). Install with {extra}."
        ) from exc
    cls = getattr(module, class_name)
    return cls(model_id, **kwargs)
