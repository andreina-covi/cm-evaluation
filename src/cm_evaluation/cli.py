"""CLI: print-paths, download-model, smoke, evaluate, select-items, visualize.

Paths are always passed on the command (cm-benchmark style). There are no
machine-specific defaults.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Optional, Sequence

from cm_evaluation.config import (
    API_KEY_ENV,
    model_slug,
    resolve_experiment_config,
    validate_experiment_config,
)
from cm_evaluation.paths import (
    ENV_KEEP_HF_ENV,
    QWEN3_VL_8B_DISK_GB,
    load_eval_config,
    pin_hf_env,
    resolve_paths,
)


class ConfigError(Exception):
    """Bad --config or model flags; reported without a traceback."""


def _add_data_root(parser: argparse.ArgumentParser, *, required: bool = True) -> None:
    parser.add_argument(
        "--data-root",
        type=Path,
        required=required,
        default=None,
        help=(
            "Directory for local model weights (HF cache) and, unless --results-root "
            "is given, results."
            + ("" if required else " Required for local models; API models only need "
               "a results location (--data-root or --results-root).")
        ),
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=None,
        help="Where run JSONL/stats are written (default: <data-root>/results).",
    )
    parser.add_argument(
        "--hf-home",
        type=Path,
        default=None,
        help="Hugging Face home (default: <data-root>/models/hf).",
    )


def _add_frames_root(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--frames-root",
        type=Path,
        default=None,
        help="Root of episode image folders. Relative item image_paths are resolved here.",
    )


def _add_model_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--provider",
        choices=["local", "openai", "anthropic"],
        default=None,
        help="Inference provider (default: configs/eval.yaml default_provider, else local).",
    )
    parser.add_argument(
        "--backend",
        default=None,
        help="Runner name (default: qwen3_vl for local, openai, anthropic).",
    )
    parser.add_argument("--model-id", default=None)
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Experiment YAML. Defaults to configs/eval.yaml.",
    )


def _add_paid_api_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--allow-paid-api",
        action="store_true",
        help=(
            "Required to send requests to openai or anthropic (billed). Without it, "
            "the command reports what it would send and stops."
        ),
    )


def _paths_from_ns(ns: argparse.Namespace):
    """Raises ``ConfigError`` when neither --data-root nor --results-root is given."""
    try:
        return _resolve_ns_paths(ns)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc


def _local_needs_data_root(cfg, ns: argparse.Namespace) -> bool:
    if cfg.provider == "local" and ns.data_root is None:
        print(
            "Local models need --data-root: it is where the weights are stored.",
            file=sys.stderr,
        )
        return False
    return True


def _resolve_ns_paths(ns: argparse.Namespace):
    return resolve_paths(
        data_root=ns.data_root,
        frames_root=getattr(ns, "frames_root", None),
        results_root=getattr(ns, "results_root", None),
        hf_home=getattr(ns, "hf_home", None),
    )


def _experiment_from_ns(ns: argparse.Namespace):
    config_path = getattr(ns, "config", None)
    try:
        raw = load_eval_config(path=config_path) if config_path else load_eval_config()
        return resolve_experiment_config(
            raw,
            provider=getattr(ns, "provider", None),
            backend=getattr(ns, "backend", None),
            model_id=getattr(ns, "model_id", None),
            local_files_only=bool(getattr(ns, "offline", False)),
        )
    except (FileNotFoundError, ValueError) as exc:
        raise ConfigError(str(exc)) from exc


def _api_allowed(cfg, ns: argparse.Namespace, workload: str) -> bool:
    """Paid providers need --allow-paid-api and their key. Local runs always pass.

    An exported key or a config's ``default_provider`` is never consent to spend.
    """
    if cfg.provider not in API_KEY_ENV:
        return True
    if not ns.allow_paid_api:
        print(
            f"Not sent: {workload} to {cfg.provider} model {cfg.model_id}. "
            "This is billed to your API key. Add --allow-paid-api to run it.",
            file=sys.stderr,
        )
        return False
    try:
        validate_experiment_config(cfg, require_api_keys=True)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return False
    return True


def cmd_print_paths(ns: argparse.Namespace) -> int:
    paths = _paths_from_ns(ns)
    cfg = _experiment_from_ns(ns)
    payload = {
        "data_root": str(paths.data_root),
        "hf_home": str(paths.hf_home),
        "hf_hub_cache": str(paths.hf_hub_cache),
        "models_root": str(paths.models_root),
        "results_root": str(paths.results_root),
        "frames_root": str(paths.frames_root) if paths.frames_root else None,
        "keep_hf_env": os.environ.get(ENV_KEEP_HF_ENV) == "1",
        "provider": cfg.provider,
        "backend": cfg.backend,
        "model_id": cfg.model_id,
        "approx_model_disk_gb": QWEN3_VL_8B_DISK_GB,
        "min_free_gb": cfg.min_free_gb,
        "disk": paths.disk_usage(),
        "layout": {
            "weights": f"{paths.hf_hub_cache}/models--Qwen--Qwen3-VL-8B-Instruct/",
            "frames": "<frames-root>/<episode>/images/img_<t>.png",
            "runs": f"{paths.results_root}/{cfg.provider}/{model_slug(cfg.model_id)}/run_<stamp>/",
        },
    }
    print(json.dumps(payload, indent=2))
    return 0


def cmd_download_model(ns: argparse.Namespace) -> int:
    paths = _paths_from_ns(ns)
    paths.ensure_layout()
    applied = pin_hf_env(paths)
    cfg = _experiment_from_ns(ns)
    model_id = cfg.model_id
    min_free = float(
        ns.min_free_gb if ns.min_free_gb is not None else cfg.min_free_gb or 25
    )
    usage = shutil.disk_usage(paths.data_root)
    free_gb = usage.free / (1024**3)
    print(
        f"data_root={paths.data_root}\n"
        f"HF_HOME={applied.get('HF_HOME', '(kept)')}\n"
        f"free_gb={free_gb:.1f} required_gb={min_free:.1f} model={model_id}"
    )
    if free_gb < min_free and not ns.force:
        print(
            f"Refusing download: only {free_gb:.1f} GB free on {paths.data_root}. "
            f"Need ~{QWEN3_VL_8B_DISK_GB:.0f} GB for Qwen3-VL-8B-Instruct plus slack "
            f"(threshold {min_free:.0f} GB). Use --force to override.",
            file=sys.stderr,
        )
        return 2

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        print(
            "download-model needs huggingface_hub. "
            'Install with: pip install -e ".[local]"',
            file=sys.stderr,
        )
        raise SystemExit(2) from exc

    local_dir = paths.snapshot_dir(model_id) if ns.snapshot else None
    if local_dir is not None:
        local_dir.parent.mkdir(parents=True, exist_ok=True)
        print(
            "WARNING: --snapshot writes a second copy besides HF_HUB_CACHE. "
            "Skip it unless you need a portable folder.",
            file=sys.stderr,
        )
    dest = snapshot_download(
        repo_id=model_id,
        cache_dir=str(paths.hf_hub_cache),
        local_dir=str(local_dir) if local_dir else None,
        local_files_only=ns.offline,
    )
    print(f"model ready at {dest}")
    return 0


def cmd_smoke(ns: argparse.Namespace) -> int:
    cfg = _experiment_from_ns(ns)
    if not _local_needs_data_root(cfg, ns):
        return 2
    if cfg.provider == "local":
        # smoke writes no results: only a local model touches the disk.
        paths = _paths_from_ns(ns)
        paths.ensure_layout()
        pin_hf_env(paths)
    images = [Path(p) for p in ns.images]
    missing = [p for p in images if not p.is_file()]
    if missing:
        print(f"Missing images: {missing}", file=sys.stderr)
        return 2
    if not _api_allowed(cfg, ns, f"1 question ({len(images)} images)"):
        return 2
    from cm_evaluation.models.factory import create_runner
    from cm_evaluation.protocol import SYSTEM_INSTRUCTION

    runner = create_runner(
        provider=cfg.provider,
        backend=cfg.backend,
        model_id=cfg.model_id,
        **cfg.runner_kwargs,
    )
    result = runner.generate(
        images,
        system=SYSTEM_INSTRUCTION,
        question=ns.question,
        max_new_tokens=cfg.max_new_tokens_smoke,
        do_sample=False,
    )
    print("Result:", result.text)
    return 0


def parse_constructs(raw: Optional[Sequence[str]]) -> Optional[set[str]]:
    if not raw:
        return None
    names: set[str] = set()
    for token in raw:
        names.update(part.strip() for part in token.split(",") if part.strip())
    return names or None


def cmd_evaluate(ns: argparse.Namespace) -> int:
    cfg = _experiment_from_ns(ns)
    if not _local_needs_data_root(cfg, ns):
        return 2
    paths = _paths_from_ns(ns)
    if cfg.provider == "local":
        paths.ensure_layout()
        pin_hf_env(paths)
    item_sources = list(ns.items)
    missing = [p for p in item_sources if not Path(p).exists()]
    if missing:
        print(f"No items at {missing[0]}.", file=sys.stderr)
        return 2
    constructs = parse_constructs(ns.constructs)
    if ns.limit is not None and ns.limit < 1:
        print("--limit must be >= 1.", file=sys.stderr)
        return 2
    if ns.per_cell is not None and ns.per_cell < 1:
        print("--per-cell must be >= 1.", file=sys.stderr)
        return 2
    if ns.item_ids is not None and ns.per_cell is not None:
        print("Pass either --item-ids or --per-cell.", file=sys.stderr)
        return 2
    from cm_evaluation.items import (
        item_n_frames,
        iter_items,
        select_by_construct_and_frames,
    )
    from cm_evaluation.pilot import load_item_id_list, take_item_ids
    from cm_evaluation.models.factory import create_runner
    from cm_evaluation.run import assert_resume_compatible, evaluate_items, new_run_dir

    experiment = cfg.public_dict()
    run_config = {
        **experiment,
        "items": [str(p) for p in item_sources],
        "constructs": sorted(constructs) if constructs else None,
        "limit": ns.limit,
        "per_cell": ns.per_cell,
        "item_ids": None,
        "include_class4": ns.include_class4,
        "frame_budget": ns.frame_budget,
        "data_root": str(paths.data_root) if paths.data_root else None,
        "results_root": str(paths.results_root),
        "frames_root": str(paths.frames_root) if paths.frames_root else None,
    }
    items = list(
        iter_items(
            item_sources,
            constructs=constructs,
            include_class4=ns.include_class4,
            frame_budget=ns.frame_budget,
            limit=None if ns.per_cell is not None or ns.item_ids is not None else ns.limit,
        )
    )
    if ns.item_ids is not None:
        try:
            wanted = load_item_id_list(ns.item_ids)
            items = take_item_ids(items, wanted)
        except (OSError, ValueError) as exc:
            print(str(exc), file=sys.stderr)
            return 2
        if ns.limit is not None:
            items = items[: ns.limit]
        run_config["item_ids"] = [item.get("item_id") for item in items]
        print(f"selected {len(items)} items from {ns.item_ids}")
    elif ns.per_cell is not None:
        pool = len(items)
        items = select_by_construct_and_frames(items, ns.per_cell)
        if ns.limit is not None:
            items = items[: ns.limit]
        _print_cell_selection(items, pool=pool, per_cell=ns.per_cell)
    if not items:
        print(f"No ok items under {item_sources}", file=sys.stderr)
        return 2
    if ns.circular:
        from cm_evaluation.circular import expand_circular

        n_base = len(items)
        items = list(expand_circular(items))
        run_config["circular"] = True
        print(f"circular: {n_base} items -> {len(items)} requests (every option rotation)")
    # Select first: nothing is written and no client exists until this passes.
    n_images = sum(item_n_frames(item) for item in items)
    if not _api_allowed(cfg, ns, f"{len(items)} items ({n_images} images)"):
        return 2
    if ns.run_dir:
        run_dir = Path(ns.run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        existing_path = run_dir / "config.json"
        if existing_path.is_file() and not ns.no_resume:
            existing = json.loads(existing_path.read_text())
            try:
                assert_resume_compatible(existing, run_config)
            except ValueError as exc:
                print(str(exc), file=sys.stderr)
                return 2
    else:
        run_dir = new_run_dir(paths.results_root, model_slug(cfg.model_id), cfg.provider)
        run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(run_config, indent=2, default=str))
    print(f"run_dir={run_dir}")
    runner = create_runner(
        provider=cfg.provider,
        backend=cfg.backend,
        model_id=cfg.model_id,
        **cfg.runner_kwargs,
    )
    records = evaluate_items(
        runner,
        items,
        paths=paths,
        run_dir=run_dir,
        max_new_tokens_mcq=cfg.max_new_tokens_mcq,
        max_new_tokens_nav=cfg.max_new_tokens_nav,
        do_sample=cfg.do_sample,
        resume=not ns.no_resume,
        experiment=experiment,
        frame_selection=cfg.frame_selection,
        max_frames=cfg.max_frames,
    )
    summary_path = run_dir / "summary.json"
    print(summary_path.read_text() if summary_path.is_file() else f"n={len(records)}")
    return 0


def _print_cell_selection(items: list[dict], *, pool: int, per_cell: int) -> None:
    from collections import Counter

    from cm_evaluation.items import item_n_frames

    counts: Counter[tuple[str, int]] = Counter(
        (str(item.get("construct") or "unknown"), item_n_frames(item)) for item in items
    )
    print(
        f"selected {len(items)} of {pool} items: "
        f"up to {per_cell} for each construct and frame count ({len(counts)} cells)"
    )
    for (construct, n_frames), count in sorted(counts.items()):
        print(f"  {construct}  n_frames={n_frames}  n={count}")


def cmd_select_items(ns: argparse.Namespace) -> int:
    """Write selection.json and smoke_ids.json drawn from the items on this machine."""
    from cm_evaluation.items import item_n_frames, iter_items
    from cm_evaluation.pilot import (
        PILOT_SEED,
        n_by_cell,
        select_by_tier,
        select_items,
        selection_manifest,
    )

    if ns.per_construct < 1:
        print("--per-construct must be >= 1.", file=sys.stderr)
        return 2
    if ns.per_tier is not None and ns.per_tier < 1:
        print("--per-tier must be >= 1.", file=sys.stderr)
        return 2
    missing = [p for p in ns.items if not Path(p).exists()]
    if missing:
        print(f"No items at {missing[0]}.", file=sys.stderr)
        return 2
    items = list(iter_items(list(ns.items), frame_budget=ns.frame_budget))
    if not items:
        print(f"No ok items under {ns.items}", file=sys.stderr)
        return 2
    seed = PILOT_SEED if ns.seed is None else ns.seed
    shortfalls: list[str] = []
    if ns.per_tier is not None:
        selected = select_by_tier(items, per_tier=ns.per_tier, seed=seed, shortfalls=shortfalls)
        if ns.strict and shortfalls:
            print(f"{shortfalls[0]}. Drop --strict to take what is available.", file=sys.stderr)
            return 2
    else:
        try:
            selected = select_items(
                items,
                per_construct=ns.per_construct,
                seed=seed,
                strict=ns.strict,
                shortfalls=shortfalls,
            )
        except ValueError as exc:
            print(f"{exc} Drop --strict to take what is available.", file=sys.stderr)
            return 2
    if not selected:
        print("No multiple-choice item matches the selection rules.", file=sys.stderr)
        return 2
    manifest = selection_manifest(selected, seed=seed, per_construct=ns.per_construct)
    manifest["items"] = [str(p) for p in ns.items]
    if ns.per_tier is not None:
        manifest["per_construct"] = None
        manifest["per_tier"] = ns.per_tier
        manifest["question_style"] = "concise"
        manifest["n_by_cell"] = n_by_cell(selected)
        manifest["n_images"] = sum(item_n_frames(item) for item in selected)
        manifest["frame_budget"] = ns.frame_budget
    out = Path(ns.output)
    out.mkdir(parents=True, exist_ok=True)
    selection_path = out / "selection.json"
    smoke_path = out / "smoke_ids.json"
    selection_path.write_text(json.dumps(manifest, indent=2) + "\n")
    smoke_path.write_text(json.dumps({"item_ids": manifest["smoke_item_ids"]}, indent=2) + "\n")

    by_id = {str(item.get("item_id")): item for item in selected}
    per = f"{ns.per_tier} per construct and tier" if ns.per_tier else f"{ns.per_construct} per construct"
    print(f"read {len(items)} items, selected {len(selected)} ({per}, seed {seed})")
    counts = manifest.get("n_by_cell") or manifest["n_by_construct"]
    for cell, n in counts.items():
        print(f"  {cell}: {n}")
    if ns.per_tier is not None:
        print(f"  images: {manifest['n_images']}")
    for note in shortfalls:
        print(f"  short: {note}")
    print(f"{selection_path}")
    print(f"{smoke_path}")
    for item_id in manifest["smoke_item_ids"]:
        print(f"  smoke: {item_id} ({item_n_frames(by_id[item_id])} frames)")
    return 0


def cmd_visualize(ns: argparse.Namespace) -> int:
    from cm_evaluation.visualize import visualize

    try:
        written = visualize(ns.results, ns.output, all_runs=ns.all_runs)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    for path in written:
        print(path)
    if not written:
        print("No figures (empty summary groups).", file=sys.stderr)
        return 2
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cm-eval",
        description="Evaluate cm-benchmark items on vision-language models.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_paths = sub.add_parser("print-paths", help="Show the layout implied by --data-root")
    _add_data_root(p_paths)
    _add_frames_root(p_paths)
    _add_model_flags(p_paths)
    p_paths.set_defaults(func=cmd_print_paths)

    p_dl = sub.add_parser("download-model", help="Download a local Hugging Face model into --data-root")
    _add_data_root(p_dl)
    _add_model_flags(p_dl)
    p_dl.add_argument("--min-free-gb", type=float, default=None)
    p_dl.add_argument("--force", action="store_true")
    p_dl.add_argument("--offline", action="store_true")
    p_dl.add_argument(
        "--snapshot",
        action="store_true",
        help="Also copy weights to models/snapshots/ (uses extra disk; off by default)",
    )
    p_dl.set_defaults(func=cmd_download_model)

    p_smoke = sub.add_parser("smoke", help="Sequential images + one spatial question (no item JSON)")
    _add_data_root(p_smoke, required=False)
    _add_model_flags(p_smoke)
    p_smoke.add_argument("--images", nargs="+", required=True)
    p_smoke.add_argument("--question", required=True)
    p_smoke.add_argument("--offline", action="store_true")
    _add_paid_api_flag(p_smoke)
    p_smoke.set_defaults(func=cmd_smoke)

    p_eval = sub.add_parser("evaluate", help="Score frozen items; write JSONL + per-construct stats")
    _add_data_root(p_eval, required=False)
    _add_frames_root(p_eval)
    _add_model_flags(p_eval)
    p_eval.add_argument(
        "--items",
        type=Path,
        nargs="+",
        required=True,
        metavar="PATH",
        help=(
            "Path to items JSON, a scene folder, or a root of scene folders "
            "(items/<scene>/items_<scene>.json). Put the path immediately after "
            "this flag. Repeat to pass several roots."
        ),
    )
    p_eval.add_argument(
        "--constructs",
        nargs="+",
        metavar="ID",
        default=None,
        help=(
            "Construct ids to score, separated by spaces or commas "
            "(e.g. invisible_displacement spatial_updating)."
        ),
    )
    p_eval.add_argument("--limit", type=int, default=None)
    p_eval.add_argument(
        "--circular",
        action="store_true",
        help=(
            "Ask each multiple-choice item once per rotation of its options (4x the calls "
            "for 4 options); summary.json adds 'circular': correct only if right in every "
            "rotation. Rotation 0 keeps the item id, so the ordinary tables are unchanged."
        ),
    )
    p_eval.add_argument(
        "--per-cell",
        type=int,
        default=None,
        metavar="N",
        help=(
            "From every construct and frame count in the filtered items, keep up to N. "
            "Frame count is len(image_paths). Omit to score every matching item. "
            "--limit, if also set, caps the total after this selection."
        ),
    )
    p_eval.add_argument(
        "--item-ids",
        type=Path,
        default=None,
        help=(
            "JSON list, or an object with item_ids, selecting exactly those items "
            "in that order. Free-action ids in the list need --include-class4."
        ),
    )
    p_eval.add_argument(
        "--include-class4",
        action="store_true",
        help=(
            "Also score the class-4 free-action diagnostic (no options). "
            "Class-4 items that have options are already included and letter-matched."
        ),
    )
    p_eval.add_argument(
        "--frame-budget",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Keep items generated for this image budget (item.frame_budgets). "
            "Unbudgeted items are always kept. Omit to score every variant."
        ),
    )
    p_eval.add_argument("--run-dir", type=Path, default=None)
    p_eval.add_argument("--offline", action="store_true")
    p_eval.add_argument("--no-resume", action="store_true")
    _add_paid_api_flag(p_eval)
    p_eval.set_defaults(func=cmd_evaluate)

    p_sel = sub.add_parser(
        "select-items",
        help="Pick N items per construct (selection.json) and 2 smoke items (smoke_ids.json)",
    )
    p_sel.add_argument(
        "--items",
        type=Path,
        nargs="+",
        required=True,
        metavar="PATH",
        help="Items JSON, scene folder, or root of scene folders (same as evaluate).",
    )
    p_sel.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Folder where selection.json and smoke_ids.json are written.",
    )
    p_sel.add_argument(
        "--per-construct",
        type=int,
        default=8,
        metavar="N",
        help="Items per construct (default: 8, so 48 for the 6 constructs).",
    )
    p_sel.add_argument(
        "--per-tier",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Instead of --per-construct: N concise items per (construct, difficulty tier), "
            "one frame variant per question, SWM count left out. Cells with fewer items are "
            "reported as short."
        ),
    )
    p_sel.add_argument(
        "--frame-budget",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Only items generated for this image budget (item.frame_budgets), e.g. 32 for a "
            "cheap split or 128 for long spans. Omit to allow every variant (the one with "
            "the most frames is kept per question)."
        ),
    )
    p_sel.add_argument("--seed", type=int, default=None, help="Random seed (default: the pilot seed).")
    p_sel.add_argument(
        "--strict",
        action="store_true",
        help="Fail if a construct has fewer than N items (default: take what exists).",
    )
    p_sel.set_defaults(func=cmd_select_items)

    p_viz = sub.add_parser(
        "visualize",
        help="Figures from evaluate run folders; with several models, a by-construct comparison",
    )
    p_viz.add_argument(
        "--results",
        type=Path,
        nargs="+",
        required=True,
        metavar="PATH",
        help="One run directory (summary.json / predictions.jsonl) or a parent of several runs.",
    )
    p_viz.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Directory for PNG figures and comparison CSVs.",
    )
    p_viz.add_argument(
        "--all-runs",
        action="store_true",
        help="Compare every run, not only the latest usable run per model.",
    )
    p_viz.set_defaults(func=cmd_visualize)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    ns = parser.parse_args(argv)
    try:
        return int(ns.func(ns))
    except ConfigError as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
