"""Circular evaluation: option rotations, answer remapping, and every-rotation scoring."""

from cm_evaluation.circular import circular_metrics, expand_circular, rotate_item
from cm_evaluation.stats import summarize


def _item(item_id="i1", answer="B"):
    return {
        "item_id": item_id,
        "construct": "spatial_updating",
        "options": {"A": "left", "B": "right", "C": "ahead", "D": "behind"},
        "answer": answer,
        "distractor_rationale": {"A": "mirrored", "B": "correct", "C": "x", "D": "y"},
    }


def test_rotation_moves_texts_and_keeps_the_answer_text():
    item = _item()
    for shift in range(4):
        rot = rotate_item(item, shift)
        assert rot["options"][rot["answer"]] == "right"
        assert rot["distractor_rationale"][rot["answer"]] == "correct"
        assert sorted(rot["options"].values()) == sorted(item["options"].values())
        assert rot["circular_of"] == "i1" and rot["circular_shift"] == shift
    assert rotate_item(item, 0)["item_id"] == "i1"
    one = rotate_item(item, 1)
    assert one["item_id"] == "i1@c1"
    assert one["options"] == {"A": "right", "B": "ahead", "C": "behind", "D": "left"}
    assert one["answer"] == "A"
    # The stored item is untouched.
    assert item["options"]["A"] == "left" and item["answer"] == "B"


def test_expand_gives_every_rotation_with_the_correct_letter_once_each():
    items = list(expand_circular([_item(), {"item_id": "nav", "options": {}}]))
    assert [i["item_id"] for i in items] == ["i1", "i1@c1", "i1@c2", "i1@c3", "nav"]
    assert sorted(i["answer"] for i in items[:4]) == ["A", "B", "C", "D"]


def _record(item, predicted):
    return {
        "item_id": item["item_id"],
        "construct": item["construct"],
        "options": item["options"],
        "gold": item["answer"],
        "circular_of": item["circular_of"],
        "circular_shift": item["circular_shift"],
        "score": {"kind": "mcq", "predicted": predicted, "correct": predicted == item["answer"], "parse_ok": True},
    }


def test_circular_metrics_need_every_rotation_right():
    good = [_record(r, r["answer"]) for r in expand_circular([_item("i1")])]
    # Always answers "A": right only when the answer moved to A.
    biased = [_record(r, "A") for r in expand_circular([_item("i2")])]
    partial = [_record(r, r["answer"]) for r in list(expand_circular([_item("i3")]))[:2]]
    out = circular_metrics(good + biased + partial)
    row = out["by_construct"]["spatial_updating"]
    assert row["n_items"] == 2 and row["n_correct"] == 1 and row["accuracy"] == 0.5
    assert row["n_incomplete"] == 1
    assert row["mean_rotation_accuracy"] == (4 + 1) / 8
    assert row["plain_accuracy"] == 0.5  # i1 right at rotation 0; i2's rotation-0 answer is B


def test_summary_tables_count_each_item_once():
    records = [_record(r, r["answer"]) for r in expand_circular([_item("i1")])]
    summary = summarize(records)
    assert summary["n_mcq"] == 1 and summary["by_construct"]["spatial_updating"]["n"] == 1
    assert summary["circular"]["overall"]["accuracy"] == 1.0
    plain = summarize([{**records[0], "circular_of": None, "circular_shift": None}])
    assert "circular" not in plain
