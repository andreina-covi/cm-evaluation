import json

import pytest
import yaml

from cm_evaluation.config import resolve_experiment_config
from cm_evaluation.paths import REPO_ROOT, load_eval_config
from cm_evaluation.pilot import (
    MODEL_PRICES_USD_PER_MTOK,
    PILOT_EXCLUDED_IDS,
    PILOT_QUOTAS,
    PILOT_SEED,
    anthropic_image_tokens,
    estimate_cost,
    load_item_id_list,
    openai_image_tokens,
    select_pilot_items,
    selection_manifest,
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


def test_pilot_subset_is_stable_and_covers_quotas() -> None:
    items = _pool()
    first = select_pilot_items(items, seed=PILOT_SEED)
    second = select_pilot_items(items, seed=PILOT_SEED)
    assert [item["item_id"] for item in first] == [item["item_id"] for item in second]
    expected = sum(row[-1] for row in PILOT_QUOTAS)
    assert len(first) == expected == 50
    styles = [item["question_style"] for item in first]
    assert styles.count("concise") == 25
    assert styles.count("verbose") == 25
    assert any(len(item["image_paths"]) == 1 for item in first)
    assert any(len(item["image_paths"]) > 1 for item in first)
    manifest = selection_manifest(first)
    assert manifest["smoke_item_ids"]
    assert manifest["include_class4"] is False
    assert manifest["item_ids"] == [item["item_id"] for item in first]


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
    other = select_pilot_items(items, seed=PILOT_SEED + 1)
    assert [item["item_id"] for item in other] != [
        item["item_id"] for item in select_pilot_items(items, seed=PILOT_SEED)
    ]


def test_excluded_ids_are_removed_after_the_draw() -> None:
    items = _pool()
    drawn = select_pilot_items(items)
    target = drawn[0]
    target["item_id"] = sorted(PILOT_EXCLUDED_IDS)[0]
    quota = (target["construct"], target["question_style"], "single", None, None, 1)
    assert select_pilot_items([target], quotas=[quota]) == []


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
    assert n_items == sum(row[-1] for row in PILOT_QUOTAS) - len(PILOT_EXCLUDED_IDS)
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


def test_lenient_draw_takes_what_exists() -> None:
    items = [i for i in _pool() if i["construct"] != "route_knowledge"]
    with pytest.raises(ValueError):
        select_pilot_items(items)
    notes: list[str] = []
    drawn = select_pilot_items(items, strict=False, shortfalls=notes)
    assert len(drawn) == 50 - 8
    assert len(notes) == 2 and all("route_knowledge" in n for n in notes)


def test_select_items_cli_writes_both_files(tmp_path) -> None:
    from cm_evaluation.cli import main

    items_path = tmp_path / "items.json"
    pool = [{**item, "options": {"A": "a", "B": "b", "C": "c", "D": "d"}} for item in _pool()]
    items_path.write_text(json.dumps(pool))
    out = tmp_path / "server"
    assert main(["select-items", "--items", str(items_path), "--output", str(out)]) == 0
    selection = load_item_id_list(out / "selection.json")
    smoke = load_item_id_list(out / "smoke_ids.json")
    assert len(selection) == 50
    assert len(smoke) == 2 and set(smoke) <= set(selection)
    again = tmp_path / "again"
    assert main(["select-items", "--items", str(items_path), "--output", str(again)]) == 0
    assert load_item_id_list(again / "selection.json") == selection


def test_example_id_list_selects_items_in_order(tiny_items_json) -> None:
    from cm_evaluation.items import iter_items

    ids = load_item_id_list(REPO_ROOT / "tests" / "fixtures" / "item_ids_example.json")
    picked = take_item_ids(list(iter_items(tiny_items_json)), ids)
    assert [item["item_id"] for item in picked] == ["tiny-swm-001", "tiny-ego-001"]
    with pytest.raises(ValueError, match="not in the filtered items"):
        take_item_ids(picked, ["absent"])
