"""Shared VLM runner interface. Provider-specific inference stays in runners."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Protocol, Sequence


class InferenceError(Exception):
    """A provider request failed after the visual input was accepted."""


class PermanentInferenceError(InferenceError):
    """Do not retry: authentication, unknown model, or invalid parameters."""


class UnsupportedInputError(InferenceError):
    """This provider cannot process the requested visual input as-is."""


@dataclass
class GenerationResult:
    text: str
    n_images: int
    max_new_tokens: int
    model_id: Optional[str] = None
    provider: Optional[str] = None
    backend: Optional[str] = None
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    reasoning_tokens: Optional[int] = None
    latency_seconds: Optional[float] = None
    finish_reason: Optional[str] = None
    request_id: Optional[str] = None


class ModelRunner(Protocol):
    model_id: str
    provider: str
    backend: str

    def generate(
        self,
        image_paths: Sequence[str | Path],
        *,
        system: str,
        question: str,
        max_new_tokens: int,
        do_sample: bool = False,
    ) -> GenerationResult: ...
