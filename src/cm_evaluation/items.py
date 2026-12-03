"""Load cm-benchmark item JSON (``items_<scene>.json`` roots)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence


def list_item_jsons(folder: str | Path) -> list[Path]:
    """Same layout as cm-benchmark ``generate_items --output_path``."""
    path = Path(folder)
    if path.is_file():
        if path.suffix != ".json":
            raise FileNotFoundError(f"Expected an items JSON file or folder, got {path}")
        return [path.resolve()]
    if not path.is_dir():
        raise NotADirectoryError(path)

    nested = sorted(
        child
        for child in path.glob("*/*.json")
        if child.is_file() and child.name.startswith("items_")
    )
    if nested:
        return [child.resolve() for child in nested]

    direct = sorted(
        child
        for child in path.glob("*.json")
        if child.is_file() and child.name.startswith("items_")
    )
    if direct:
        return [child.resolve() for child in direct]

    raise FileNotFoundError(
        f"No items_*.json under {path}. Pass generate_items output "
        "(items/<scene_id>/items_<scene_id>.json)."
    )


def load_item_file(path: str | Path) -> list[dict[str, Any]]:
    payload = json.loads(Path(path).read_text())
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict) and "items" in payload:
        return list(payload["items"])
    raise ValueError(f"Unrecognized items payload in {path}")


def item_frame_budgets(item: dict[str, Any]) -> Optional[list[int]]:
    """Budgets this item's ``image_paths`` were generated for (``frames.budgets``)."""
    raw = item.get("frame_budgets")
    if raw is None:
        extra = item.get("context") or item.get("extra") or {}
        raw = extra.get("frame_budgets") if isinstance(extra, dict) else None
    if not raw:
        return None
    return [int(value) for value in raw]


def matches_frame_budget(item: dict[str, Any], budget: Optional[int]) -> bool:
    """Keep unbudgeted items; keep budgeted items only when ``budget`` is in the list."""
    if budget is None:
        return True
    budgets = item_frame_budgets(item)
    if not budgets:
        return True
    return int(budget) in budgets


def item_n_frames(item: dict[str, Any]) -> int:
    """Images this item would send: the length of ``image_paths``."""
    return len(item.get("image_paths") or [])


def select_by_construct_and_frames(
    items: Sequence[dict[str, Any]],
    per_cell: int,
) -> list[dict[str, Any]]:
    """Keep up to ``per_cell`` items for each construct and frame count.

    Cells are ``(construct, len(image_paths))``. Within a cell the first items
    in input order are kept, so the same item files always yield the same set.
    """
    if per_cell < 1:
        raise ValueError("per_cell must be >= 1")
    taken: dict[tuple[str, int], int] = {}
    selected: list[dict[str, Any]] = []
    for item in items:
        key = (str(item.get("construct") or "unknown"), item_n_frames(item))
        count = taken.get(key, 0)
        if count >= per_cell:
            continue
        taken[key] = count + 1
        selected.append(item)
    return selected


def iter_items(
    folder: str | Path | Sequence[str | Path],
    *,
    constructs: Optional[set[str]] = None,
    status: str = "ok",
    include_class4: bool = False,
    frame_budget: Optional[int] = None,
    limit: Optional[int] = None,
) -> Iterator[dict[str, Any]]:
    from cm_evaluation.protocol import is_free_action

    sources = folder if isinstance(folder, (list, tuple)) else [folder]
    yielded = 0
    for source in sources:
        for json_path in list_item_jsons(source):
            for item in load_item_file(json_path):
                if status and item.get("status") != status:
                    continue
                construct = item.get("construct")
                if constructs and construct not in constructs:
                    continue
                # Class-4 items with options are ordinary MCQs. The free-action
                # diagnostic subset has no options and stays behind this flag.
                if is_free_action(item) and not include_class4:
                    continue
                if not matches_frame_budget(item, frame_budget):
                    continue
                yield item
                yielded += 1
                if limit is not None and yielded >= limit:
                    return


def resolve_image_path(
    raw: str,
    *,
    frames_root: Optional[Path] = None,
    extra_roots: Optional[list[Path]] = None,
) -> Path:
    """Resolve an item ``image_paths`` entry against ``frames_root``."""
    path = Path(raw)
    if path.is_file():
        return path.resolve()

    candidates: list[Path] = []
    roots: list[Path] = []
    if path.is_absolute():
        candidates.append(path)
    if frames_root is not None:
        roots.append(frames_root)
    if extra_roots:
        roots.extend(extra_roots)
    if not path.is_absolute():
        for root in roots:
            candidates.append(root / raw)

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    name = Path(raw).name
    if name.startswith("img_"):
        for root in roots:
            matches = list(root.glob(f"**/images/{name}"))
            if len(matches) == 1:
                return matches[0].resolve()
    raise FileNotFoundError(f"Image not found: {raw}")
