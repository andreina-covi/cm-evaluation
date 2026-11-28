from pathlib import Path

from cm_evaluation.frames import frame_caption, labeled_frames, select_frames
import pytest


def test_labeled_frames_preserve_order(tmp_path: Path) -> None:
    a = tmp_path / "img_0.png"
    b = tmp_path / "img_1.png"
    a.write_bytes(b"a")
    b.write_bytes(b"b")
    labeled = labeled_frames([a, b])
    assert [caption for caption, _ in labeled] == ["frame 1 of 2", "frame 2 of 2"]
    assert [path for _, path in labeled] == [a, b]


def test_select_frames_all_keeps_every_path(tmp_path: Path) -> None:
    paths = [tmp_path / f"{i}.png" for i in range(3)]
    assert select_frames(paths, strategy="all") == paths


def test_select_frames_rejects_unknown_strategy() -> None:
    with pytest.raises(ValueError, match="frame_selection"):
        select_frames([Path("x")], strategy="last")


def test_select_frames_refuses_silent_truncation() -> None:
    with pytest.raises(ValueError, match="max_frames"):
        select_frames([Path("a"), Path("b")], strategy="all", max_frames=1)


def test_frame_caption() -> None:
    assert frame_caption(1, 4) == "frame 1 of 4"
