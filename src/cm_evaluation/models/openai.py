"""OpenAI Responses API runner. Model ids come from config, not this module."""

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
    "OpenAI runner needs the openai package. Install with: pip install -e \".[openai]\""
)


def _classify_openai_error(exc: Exception) -> Exception:
    name = type(exc).__name__
    status = getattr(exc, "status_code", None)
    if name in {"AuthenticationError", "PermissionDeniedError"} or status in {401, 403}:
        raise PermanentInferenceError(str(exc)) from exc
    if name in {"NotFoundError", "BadRequestError"} or status in {400, 404, 422}:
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


def _extract_text(response: Any) -> str:
    text = getattr(response, "output_text", None)
    if text:
        return str(text)
    chunks: list[str] = []
    for item in getattr(response, "output", None) or []:
        for content in getattr(item, "content", None) or []:
            piece = getattr(content, "text", None)
            if piece:
                chunks.append(str(piece))
    return "".join(chunks)


class OpenAIRunner:
    provider = "openai"
    backend = "openai"

    def __init__(
        self,
        model_id: str,
        *,
        reasoning_effort: Optional[str] = None,
        timeout: Optional[float] = None,
    ) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError(_IMPORT_ERROR) from exc

        kwargs: dict[str, Any] = {"max_retries": 0}
        if timeout is not None:
            kwargs["timeout"] = timeout
        self.client = OpenAI(**kwargs)
        self.model_id = model_id
        self.reasoning_effort = reasoning_effort

    def generate(
        self,
        image_paths: Sequence[str | Path],
        *,
        system: str,
        question: str,
        max_new_tokens: int,
        do_sample: bool = False,
    ) -> GenerationResult:
        del do_sample  # temperature/sampling is not part of this experiment contract
        resolved = resolve_existing_images(image_paths)
        content: list[dict[str, Any]] = []
        for caption, path in labeled_frames(resolved):
            mime, payload = image_media(path)
            content.append({"type": "input_text", "text": caption})
            content.append(
                {
                    "type": "input_image",
                    "image_url": f"data:{mime};base64,{payload}",
                }
            )
        content.append({"type": "input_text", "text": question})
        request: dict[str, Any] = {
            "model": self.model_id,
            "instructions": system,
            "input": [{"role": "user", "content": content}],
            "max_output_tokens": max_new_tokens,
        }
        if self.reasoning_effort:
            request["reasoning"] = {"effort": self.reasoning_effort}

        def _call() -> Any:
            try:
                return self.client.responses.create(**request)
            except Exception as exc:
                raise _classify_openai_error(exc) from exc

        started = time.perf_counter()
        response = call_with_retry(_call)
        latency = time.perf_counter() - started
        usage = getattr(response, "usage", None)
        details = getattr(usage, "output_tokens_details", None) if usage is not None else None
        return GenerationResult(
            text=_extract_text(response),
            n_images=len(resolved),
            max_new_tokens=max_new_tokens,
            model_id=self.model_id,
            provider=self.provider,
            backend=self.backend,
            input_tokens=_usage_field(usage, "input_tokens"),
            output_tokens=_usage_field(usage, "output_tokens"),
            reasoning_tokens=_usage_field(details, "reasoning_tokens"),
            latency_seconds=latency,
            finish_reason=getattr(response, "status", None),
            request_id=getattr(response, "id", None),
        )
