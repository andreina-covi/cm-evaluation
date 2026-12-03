from cm_evaluation.scoring import parse_mcq_letter, parse_nav_actions, score_item
from cm_evaluation.stats import summarize


def test_parse_mcq_variants() -> None:
    assert parse_mcq_letter("A") == "A"
    assert parse_mcq_letter("Answer: B.") == "B"
    assert parse_mcq_letter("C. left") == "C"
    assert parse_mcq_letter("the window is on the left") is None


def test_score_mcq_match() -> None:
    item = {"construct": "egocentric_encoding", "options": {"A": "left"}, "answer": "A"}
    assert score_item(item, "A")["correct"] is True
    assert score_item(item, "B")["correct"] is False
    assert score_item(item, "")["parse_ok"] is False


def test_parse_nav_actions() -> None:
    raw = "move_ahead -> rotate_left, MoveAhead"
    assert parse_nav_actions(raw) == ["move_ahead", "rotate_left", "move_ahead"]


def test_class4_not_letter_scored() -> None:
    item = {"construct": "route_knowledge", "options": {}, "answer": "move_ahead"}
    score = score_item(item, "move_ahead, rotate_right")
    assert score["kind"] == "nav_sequence"
    assert score["correct"] is None


def test_class4_mcq_is_letter_scored() -> None:
    item = {
        "construct": "route_knowledge",
        "options": {"A": "left at the sofa", "B": "right at the sofa"},
        "answer": "A",
        "distractor_rationale": {"A": "correct", "B": "mirrored_turn"},
    }
    score = score_item(item, "A")
    assert score["kind"] == "mcq"
    assert score["correct"] is True
    assert score["chosen_mode"] == "correct"
    wrong = score_item(item, "B")
    assert wrong["correct"] is False
    assert wrong["chosen_mode"] == "mirrored_turn"


def test_summarize_per_construct() -> None:
    records = [
        {
            "construct": "egocentric_encoding",
            "n_frames": 1,
            "frame_of_reference": "egocentric",
            "class": 1,
            "question_style": "concise",
            "score": {"kind": "mcq", "correct": True, "parse_ok": True},
        },
        {
            "construct": "egocentric_encoding",
            "n_frames": 8,
            "frame_of_reference": "egocentric",
            "class": 1,
            "question_style": "verbose",
            "score": {"kind": "mcq", "correct": False, "parse_ok": True},
        },
        {
            "construct": "spatial_working_memory",
            "frame_of_reference": "egocentric",
            "class": 2,
            "question_style": "concise",
            "score": {"kind": "mcq", "correct": True, "parse_ok": True},
        },
    ]
    summary = summarize(records)
    assert summary["overall_mcq_accuracy"] == 2 / 3
    assert summary["by_construct"]["egocentric_encoding"]["accuracy"] == 0.5
    assert summary["by_construct"]["spatial_working_memory"]["n_correct"] == 1
    frames = summary["by_construct_x_n_frames"]
    ordered = summarize(
        [
            {"construct": "c", "n_frames": n, "score": {"kind": "mcq", "correct": True}}
            for n in (11, 2, 1)
        ]
    )["by_construct_x_n_frames"]
    assert list(ordered) == ["c × 1", "c × 2", "c × 11"]
    assert frames["egocentric_encoding × 1"]["n_correct"] == 1
    assert frames["egocentric_encoding × 8"]["n"] == 1


def test_summarize_uses_benchmark_swm_and_distractors() -> None:
    records = [
        {
            "item_id": "h1",
            "construct": "spatial_working_memory",
            "gold": "A",
            "options": {"A": "left", "B": "right", "C": "front", "D": "behind"},
            "item_context": {"template_mode": "heading_change", "n_turn_events": 2},
            "score": {"kind": "mcq", "predicted": "A", "correct": True, "parse_ok": True},
        },
        {
            "item_id": "c1",
            "construct": "spatial_working_memory",
            "gold": "B",
            "options": {"A": "1", "B": "2", "C": "3", "D": "4"},
            "item_context": {"template_mode": "recall_count"},
            "score": {"kind": "mcq", "predicted": "B", "correct": True, "parse_ok": True},
        },
        {
            "item_id": "id1",
            "construct": "invisible_displacement",
            "gold": "A",
            "options": {"A": "left", "B": "right", "C": "front", "D": "behind"},
            "distractor_rationale": {
                "A": "correct",
                "B": "original_location",
                "C": "ego_bank_filler",
                "D": "opposite_direction",
            },
            "item_context": {"rotation_since_last_seen": 90.0},
            "score": {
                "kind": "mcq",
                "predicted": "B",
                "correct": False,
                "parse_ok": True,
                "chosen_mode": "original_location",
            },
        },
    ]
    summary = summarize(records)
    assert summary["swm"]["heading_change"]["n"] == 1
    assert summary["swm"]["recall_count"]["majority_baseline"] == 1.0
    assert summary["distractors"]["invisible_displacement"]["rates"]["original_location"] == 1.0
    assert "<180" in summary["rotation"]["invisible_displacement"]
