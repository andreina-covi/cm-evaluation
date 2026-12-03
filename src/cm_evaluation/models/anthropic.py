"""Anthropic Messages API runner. Model ids come from config, not this module."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Optional, Sequence

from cm_evaluation.frames import labeled_frames, resolve_existing_images
from cm_evaluation.models.base import (
    GenerationResult,
    PermanentInferenceError,
)
from cm_evaluation.models.media import image_media
from cm_evaluation.models.retry import call_with_retry

_IMPORT_ERROR = (
    "Anthropic runner needs the anthropic package. "
    'Install with: pip install -e ".[anthropic]"'
)


def _classify_anthropic_error(exc: Exception) -> Exception:
    name = type(exc).__name__
    status = getattr(exc, "status_code", None)
    if name in {"AuthenticationError", "PermissionDeniedError"} or status in {401, 403}:
        raise PermanentInferenceError(str(exc)) from exc
    if name in {"BadRequestError", "NotFoundError"} or status in {400, 404, 422}:
        raise PermanentInferenceError(str(exc)) from exc
    return exc


def _usage_field(usage: Any, *names: str) -> Optional[int]:
    if usage is None:
        return None
    for name in names:
        value = getattr(usage, name, None)
        if value is None and isinstance(usage, dict):
            value = usage.get(name)
        if value is not None:
            return int(value)
    return None


def _extract_text(message: Any) -> str:
    chunks: list[str] = []
    for block in getattr(message, "content", None) or []:
        if getattr(block, "type", None) == "text":
            chunks.append(getattr(block, "text", "") or "")
        elif isinstance(block, dict) and block.get("type") == "text":
            chunks.append(str(block.get("text") or ""))
    return "".join(chunks)


class AnthropicRunner:
    provider = "anthropic"
    backend = "anthropic"

    def __init__(
        self,
        model_id: str,
        *,
        thinking: Any = None,
        effort: Optional[str] = None,
        timeout: Optional[float] = None,
    ) -> None:
        try:
            from anthropic import Anthropic
        except ImportError as exc:
            raise ImportError(_IMPORT_ERROR) from exc

        kwargs: dict[str, Any] = {"max_retries": 0}
        if timeout is not None:
            kwargs["timeout"] = timeout
        self.client = Anthropic(**kwargs)
        self.model_id = model_id
        self.thinking = thinking
        self.effort = effort

    def generate(
        self,
        image_paths: Sequence[str | Path],
        *,
        system: str,
        question: str,
        max_new_tokens: int,
        do_sample: bool = False,
    ) -> GenerationResult:
        del do_sample
        resolved = resolve_existing_images(image_paths)
        content: list[dict[str, Any]] = []
        for caption, path in labeled_frames(resolved):
            mime, payload = image_media(path)
            content.append({"type": "text", "text": caption})
            content.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": mime,
                        "data": payload,
                    },
                }
            )
        content.append({"type": "text", "text": question})
        request: dict[str, Any] = {
            "model": self.model_id,
            "max_tokens": max_new_tokens,
            "system": system,
            "messages": [{"role": "user", "content": content}],
        }
        if self.thinking:
            request["thinking"] = self.thinking
        if self.effort:
            request["output_config"] = {"effort": self.effort}

        def _call() -> Any:
            try:
                return self.client.messages.create(**request)
            except Exception as exc:
                raise _classify_anthropic_error(exc) from exc

        started = time.perf_counter()
        message = call_with_retry(_call)
        latency = time.perf_counter() - started
        usage = getattr(message, "usage", None)
        details = getattr(usage, "output_tokens_details", None)
        return GenerationResult(
            text=_extract_text(message),
            n_images=len(resolved),
            max_new_tokens=max_new_tokens,
            model_id=self.model_id,
            provider=self.provider,
            backend=self.backend,
            input_tokens=_usage_field(usage, "input_tokens"),
            output_tokens=_usage_field(usage, "output_tokens"),
            reasoning_tokens=_usage_field(details, "thinking_tokens"),
            latency_seconds=latency,
            finish_reason=getattr(message, "stop_reason", None),
            request_id=getattr(message, "id", None),
        )
