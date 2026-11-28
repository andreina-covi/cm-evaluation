"""Frame selection for evaluate. Default keeps every original frame."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

def frame_caption(index: int, n: int) -> str:
    """1-based caption matching cm-benchmark SYSTEM_INSTRUCTION (``frame i of n``)."""
    return f"frame {index} of {n}"


def resolve_existing_images(image_paths: Sequence[str | Path]) -> list[Path]:
    resolved: list[Path] = []
    for raw in image_paths:
        path = Path(raw).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        resolved.append(path)
    if not resolved:
        raise ValueError("No images provided")
    return resolved


def labeled_frames(paths: Sequence[Path]) -> list[tuple[str, Path]]:
    n = len(paths)
    return [(frame_caption(i, n), path) for i, path in enumerate(paths, start=1)]


def select_frames(
    paths: Sequence[Path],
    *,
    strategy: str = "all",
    max_frames: Optional[int] = None,
) -> list[Path]:
    """Return the frames to send. Refuses silent truncation or unknown strategies."""
    selected = list(paths)
    if strategy != "all":
        raise ValueError(
            f"Unsupported frame_selection {strategy!r}; only 'all' is enabled."
        )
    if max_frames is not None and len(selected) > max_frames:
        raise ValueError(
            f"Item has {len(selected)} frames; max_frames={max_frames} would drop "
            "frames. Refusing to change the visual input."
        )
    return selected
