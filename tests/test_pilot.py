import json

import pytest
import yaml

from cm_evaluation.config import resolve_experiment_config
from cm_evaluation.paths import REPO_ROOT, load_eval_config
from cm_evaluation.pilot import (
    DEFAULT_PER_CONSTRUCT,
    MODEL_PRICES_USD_PER_MTOK,
    PILOT_QUOTAS,
    PILOT_SEED,
    anthropic_image_tokens,
    estimate_cost,
    load_item_id_list,
    openai_image_tokens,
    select_items,
    selection_manifest,
    split_quota,
    take_item_ids,
)


def _pool() -> list[dict]:
    items = []
    for construct, style, kind, template, diagnostic, n in PILOT_QUOTAS:
        for index in range(max(n, 1) + 3):
            n_frames = 1 if kind == "single" else (4 if index % 2 == 0 else 24)
            items.append(
                {
                    "item_id": f"{construct}-{style}-{kind}-{template}-{diagnostic}-{index}",
                    "status": "ok",
                    "construct": construct,
                    "question_style": style,
                    "image_paths": ["f.png"] * n_frames,
                    "context": {
                        "template_mode": template,
                        "diagnostic_subset": diagnostic,
                    },
                }
            )
    return items


def _per_construct(items: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in items:
        counts[item["construct"]] = counts.get(item["construct"], 0) + 1
    return counts


def test_default_selection_is_stable_and_balanced() -> None:
    items = _pool()
    first = select_items(items, seed=PILOT_SEED)
    second = select_items(items, seed=PILOT_SEED)
    assert [item["item_id"] for item in first] == [item["item_id"] for item in second]
    assert DEFAULT_PER_CONSTRUCT == 8
    assert set(_per_construct(first).values()) == {8}
    assert len(first) == 48
    styles = [item["question_style"] for item in first]
    assert styles.count("concise") == styles.count("verbose") == 24
    assert any(len(item["image_paths"]) == 1 for item in first)
    assert any(len(item["image_paths"]) > 1 for item in first)
    manifest = selection_manifest(first)
    assert manifest["smoke_item_ids"]
    assert manifest["per_construct"] == 8
    assert manifest["item_ids"] == [item["item_id"] for item in first]


def test_per_construct_sets_the_count() -> None:
    picked = select_items(_pool(), per_construct=3)
    assert set(_per_construct(picked).values()) == {3}
    assert len(picked) == 18


def test_split_quota_follows_weights() -> None:
    assert split_quota(8, [2, 2, 3, 3]) == [2, 2, 2, 2]
    assert split_quota(10, [2, 2, 3, 3]) == [2, 2, 3, 3]
    assert split_quota(5, [2, 2, 3, 3]) == [1, 1, 2, 1]
    assert split_quota(1, [4, 4]) == [1, 0]


def test_short_row_borrows_from_its_construct() -> None:
    items = [
        item
        for item in _pool()
        if not (
            item["construct"] == "egocentric_encoding"
            and len(item["image_paths"]) == 1
            and item["question_style"] == "concise"
            and not item["item_id"].endswith("-0")
        )
    ]
    picked = select_items(items)
    assert _per_construct(picked)["egocentric_encoding"] == 8


def test_take_item_ids_preserves_order() -> None:
    items = [
        {"item_id": "b", "construct": "egocentric_encoding"},
        {"item_id": "a", "construct": "egocentric_encoding"},
    ]
    assert [item["item_id"] for item in take_item_ids(items, ["a", "b"])] == ["a", "b"]
    with pytest.raises(ValueError):
        take_item_ids(items, ["missing"])


def test_image_token_estimates_for_episode_frames() -> None:
    assert openai_image_tokens(396, 224) == 110
    assert anthropic_image_tokens(396, 224) == 120
    cost = estimate_cost(
        n_images=2,
        image_tokens_each=110,
        text_tokens=100,
        output_tokens=500,
        model_id="gpt-6.2-astra",
    )
    assert cost["input_tokens"] == 320
    assert cost["total_usd"] > 0


def test_draw_uses_the_seed() -> None:
    items = _pool()
    other = select_items(items, seed=PILOT_SEED + 1)
    assert [item["item_id"] for item in other] != [
        item["item_id"] for item in select_items(items, seed=PILOT_SEED)
    ]


def test_item_id_list_formats(tmp_path) -> None:
    path = tmp_path / "ids.json"
    path.write_text(json.dumps(["a", "b"]))
    assert load_item_id_list(path) == ["a", "b"]
    path.write_text(json.dumps({"item_ids": ["a"]}))
    assert load_item_id_list(path) == ["a"]
    for bad in ([], {"ids": ["a"]}, ["a", "a"]):
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            load_item_id_list(path)


def test_committed_pilot_files_agree() -> None:
    folder = REPO_ROOT / "configs" / "pilot"
    n_items = json.loads((folder / "cost_estimate.json").read_text())["subset"]["n_items"]
    assert n_items == DEFAULT_PER_CONSTRUCT * len({row[0] for row in PILOT_QUOTAS})
    prices = yaml.safe_load((folder / "pricing.yaml").read_text())["models"]
    assert {
        model: {"input": row["input_usd_per_mtok"], "output": row["output_usd_per_mtok"]}
        for model, row in prices.items()
    } == MODEL_PRICES_USD_PER_MTOK
    estimate = json.loads((folder / "cost_estimate.json").read_text())["models"]
    assert set(estimate) == set(prices)
    for model, row in estimate.items():
        cfg = resolve_experiment_config(load_eval_config(path=folder / f"{model}.yaml"))
        assert (cfg.model_id, cfg.provider) == (model, prices[model]["provider"])
        cost = estimate_cost(
            n_images=0,
            image_tokens_each=0,
            text_tokens=row["input_tokens"],
            output_tokens=n_items * cfg.max_new_tokens_mcq,
            model_id=model,
        )
        assert cost["total_usd"] == pytest.approx(row["total_usd_at_cap"], abs=0.011)


def test_missing_construct_is_reported_or_rejected() -> None:
    items = [i for i in _pool() if i["construct"] != "route_knowledge"]
    with pytest.raises(ValueError, match="route_knowledge"):
        select_items(items, strict=True)
    notes: list[str] = []
    picked = select_items(items, shortfalls=notes)
    assert len(picked) == 40
    assert notes == ["route_knowledge: wanted 8, found 0"]


def test_select_items_cli(tmp_path) -> None:
    from cm_evaluation.cli import build_parser, main

    pool = [{**item, "options": {"A": "a", "B": "b", "C": "c", "D": "d"}} for item in _pool()]
    items_path = tmp_path / "items.json"
    items_path.write_text(json.dumps(pool))
    with pytest.raises(SystemExit):
        build_parser().parse_args(["select-items", "--items", str(items_path)])

    out = tmp_path / "lists"
    assert main(["select-items", "--items", str(items_path), "--output", str(out)]) == 0
    selection = load_item_id_list(out / "selection.json")
    smoke = load_item_id_list(out / "smoke_ids.json")
    assert len(selection) == 48
    assert len(smoke) == 2 and set(smoke) <= set(selection)

    small = tmp_path / "small"
    args = ["select-items", "--items", str(items_path), "--output", str(small), "--per-construct", "2"]
    assert main(args) == 0
    assert len(load_item_id_list(small / "selection.json")) == 12
    assert main([*args[:-1], "0"]) == 2


def test_example_id_list_selects_items_in_order(tiny_items_json) -> None:
    from cm_evaluation.items import iter_items

    ids = load_item_id_list(REPO_ROOT / "tests" / "fixtures" / "item_ids_example.json")
    picked = take_item_ids(list(iter_items(tiny_items_json)), ids)
    assert [item["item_id"] for item in picked] == ["tiny-swm-001", "tiny-ego-001"]
    with pytest.raises(ValueError, match="not in the filtered items"):
        take_item_ids(picked, ["absent"])


def _tier_pool() -> list[dict]:
    items = []
    for construct in ("spatial_updating", "route_knowledge"):
        for tier, n in (("easy", 6), ("medium", 4), ("hard", 1)):
            for index in range(n):
                for style in ("concise", "verbose"):
                    items.append(
                        {
                            "item_id": f"{construct}-{tier}-{index}-{style}",
                            "status": "ok",
                            "construct": construct,
                            "question_style": style,
                            "difficulty_tier": tier,
                            "image_paths": ["f.png"] * 8,
                            "context": {},
                        }
                    )
    return items


def test_select_by_tier_draws_per_cell_and_reports_short_cells() -> None:
    from cm_evaluation.pilot import n_by_cell, select_by_tier

    shortfalls: list[str] = []
    picked = select_by_tier(_tier_pool(), per_tier=3, shortfalls=shortfalls)
    assert n_by_cell(picked) == {
        "route_knowledge / easy": 3,
        "route_knowledge / medium": 3,
        "route_knowledge / hard": 1,
        "spatial_updating / easy": 3,
        "spatial_updating / medium": 3,
        "spatial_updating / hard": 1,
    }
    assert {item["question_style"] for item in picked} == {"concise"}
    assert shortfalls == [
        "route_knowledge / hard: wanted 3, found 1",
        "spatial_updating / hard: wanted 3, found 1",
    ]
    again = select_by_tier(_tier_pool(), per_tier=3)
    assert [i["item_id"] for i in again] == [i["item_id"] for i in picked]


def test_select_by_tier_skips_count_untiered_and_duplicate_frame_variants() -> None:
    from cm_evaluation.pilot import select_by_tier

    base = {"status": "ok", "construct": "spatial_working_memory", "question_style": "concise"}
    items = [
        {**base, "item_id": "h_f16", "frame_group_id": "h", "difficulty_tier": "hard",
         "image_paths": ["f"] * 16, "context": {"template_mode": "heading_change"}},
        {**base, "item_id": "h_f32", "frame_group_id": "h", "difficulty_tier": "hard",
         "image_paths": ["f"] * 32, "context": {"template_mode": "heading_change"}},
        {**base, "item_id": "count", "difficulty_tier": "easy",
         "image_paths": ["f"] * 8, "context": {"template_mode": "recall_count"}},
        {**base, "item_id": "none", "difficulty_tier": None,
         "image_paths": ["f"] * 8, "context": {"template_mode": "heading_change"}},
    ]
    picked = select_by_tier(items, per_tier=5)
    assert [item["item_id"] for item in picked] == ["h_f32"]
