"""Shared image encoding for API runners."""

from __future__ import annotations

import base64
from pathlib import Path

from cm_evaluation.models.base import UnsupportedInputError

MIME_BY_SUFFIX = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}


def image_media(path: Path) -> tuple[str, str]:
    """Return ``(media_type, base64_payload)`` for a local image file."""
    suffix = path.suffix.lower()
    mime = MIME_BY_SUFFIX.get(suffix)
    if mime is None:
        raise UnsupportedInputError(
            f"Unsupported image format {suffix or '(none)'} for {path}"
        )
    payload = base64.b64encode(path.read_bytes()).decode("ascii")
    return mime, payload
