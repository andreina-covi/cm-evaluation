"""Qwen3-VL local runner (Transformers)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Optional, Sequence

from cm_evaluation.frames import labeled_frames, resolve_existing_images
from cm_evaluation.models.base import GenerationResult

_ML_IMPORT_ERROR = (
    "Qwen3-VL needs torch, torchvision and transformers. Install torch and torchvision for this machine "
    '(CUDA wheel if you have a GPU), then: pip install -e ".[local]"'
)


def _resolve_dtype(dtype: Any) -> Any:
    """Map config strings (``auto``, ``float16``, ``torch.float16``) to a HF dtype."""
    if dtype is None or dtype is True:
        return "auto"
    if not isinstance(dtype, str):
        return dtype
    key = dtype.strip().lower().removeprefix("torch.")
    if key in {"auto", ""}:
        return "auto"
    mapping = {
        "float16": "float16",
        "fp16": "float16",
        "half": "float16",
        "bfloat16": "bfloat16",
        "bf16": "bfloat16",
        "float32": "float32",
        "fp32": "float32",
    }
    if key not in mapping:
        raise ValueError(f"Unknown dtype {dtype!r}. Use auto, float16, or bfloat16.")
    return mapping[key]


class Qwen3VLRunner:
    """Load once, generate many. Hugging Face caches must already be pinned."""

    provider = "local"
    backend = "qwen3_vl"

    def __init__(
        self,
        model_id: str,
        *,
        dtype: Any = "auto",
        device_map: str = "auto",
        attn_implementation: Optional[str] = None,
        local_files_only: bool = False,
        local_dir: Optional[Path] = None,
    ) -> None:
        try:
            from transformers import AutoModelForImageTextToText, AutoProcessor
        except ImportError as exc:
            raise ImportError(_ML_IMPORT_ERROR) from exc

        source = str(local_dir) if local_dir is not None else model_id
        kwargs: dict[str, Any] = {
            "dtype": _resolve_dtype(dtype),
            "device_map": device_map,
            "local_files_only": local_files_only,
        }
        if attn_implementation:
            kwargs["attn_implementation"] = attn_implementation
        self.model = AutoModelForImageTextToText.from_pretrained(source, **kwargs)
        self.processor = AutoProcessor.from_pretrained(
            source, local_files_only=local_files_only
        )
        self.model_id = model_id
        self.source = source

    def generate(
        self,
        image_paths: Sequence[str | Path],
        *,
        system: str,
        question: str,
        max_new_tokens: int,
        do_sample: bool = False,
    ) -> GenerationResult:
        resolved = resolve_existing_images(image_paths)
        content: list[dict[str, Any]] = []
        for caption, path in labeled_frames(resolved):
            content.append({"type": "text", "text": caption})
            content.append({"type": "image", "image": str(path)})
        content.append({"type": "text", "text": question})
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": content},
        ]
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs = inputs.to(self.model.device)
        started = time.perf_counter()
        generated_ids = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
        )
        latency = time.perf_counter() - started
        trimmed = [
            output[len(input_ids) :]
            for input_ids, output in zip(inputs.input_ids, generated_ids)
        ]
        text = self.processor.batch_decode(
            trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
        input_tokens = int(inputs.input_ids.shape[-1])
        output_tokens = int(trimmed[0].shape[-1]) if trimmed else None
        return GenerationResult(
            text=text,
            n_images=len(resolved),
            max_new_tokens=max_new_tokens,
            model_id=self.model_id,
            provider=self.provider,
            backend=self.backend,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_seconds=latency,
        )
