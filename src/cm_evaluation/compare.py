"""Compare several models' ``evaluate`` runs: tables and figures by construct.

Each run is labelled by its model id. A run with no scored MCQ (for example one
where every request failed) is dropped, and when one model has several usable
runs the latest is kept, unless ``all_runs`` asks for every run.

Accuracies carry 95% Wilson intervals. Chance is ``1 / n_options`` averaged over
the items in each cell, because constructs differ in option count.
"""

from __future__ import annotations

import csv
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Optional

from cm_evaluation.stats import natural_key

# Categorical slots in fixed order (color follows the model, never its rank).
SERIES_COLORS = (
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
)
TEXT = "#1f1f1f"
TEXT_MUTED = "#6b6b6b"
GRID = "#e6e6e6"
CHANCE_COLOR = "#8a8a8a"
SEQUENTIAL = (
    "#cce3fd",
    "#9dc8f7",
    "#6aabf1",
    "#338ced",
    "#2370cd",
    "#1757ac",
    "#0f4a96",
)

# Frame-count bins: per-value cells hold one or two items, too few to read.
FRAME_BINS: tuple[tuple[str, int, int], ...] = (
    ("1", 1, 1),
    ("2-4", 2, 4),
    ("5-8", 5, 8),
    ("9-16", 9, 16),
    ("17-32", 17, 32),
    ("33+", 33, 10**9),
)


def run_label(run: dict[str, Any]) -> str:
    config = run.get("config") or {}
    model = config.get("model_id")
    if not model:
        for rec in run.get("records") or []:
            if rec.get("model_id"):
                model = rec["model_id"]
                break
    return str(model or run["label"])


def _n_scored(run: dict[str, Any]) -> int:
    records = run.get("records") or []
    if records:
        return sum(
            1
            for r in records
            if (r.get("score") or {}).get("kind") == "mcq"
            and (r.get("score") or {}).get("correct") is not None
        )
    return int((run.get("summary") or {}).get("n_mcq") or 0)


def select_runs(runs: list[dict[str, Any]], *, all_runs: bool = False) -> list[dict[str, Any]]:
    """Label runs by model, drop empty ones, keep the latest run per model."""
    usable: list[dict[str, Any]] = []
    for run in runs:
        if _n_scored(run) == 0:
            print(f"skipping {run['dir']}: no scored MCQ answers", file=sys.stderr)
            continue
        usable.append({**run, "model": run_label(run)})

    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for run in usable:
        by_model[run["model"]].append(run)

    chosen: list[dict[str, Any]] = []
    for model in sorted(by_model):
        group = sorted(by_model[model], key=lambda r: r["dir"].name)
        if all_runs and len(group) > 1:
            for run in group:
                chosen.append({**run, "model": f"{model} ({run['dir'].name})"})
            continue
        if len(group) > 1:
            older = ", ".join(r["dir"].name for r in group[:-1])
            print(
                f"{model}: using {group[-1]['dir'].name}, ignoring {older}"
                " (pass --all-runs to keep them)",
                file=sys.stderr,
            )
        chosen.append(group[-1])
    return chosen


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def frame_bin(n_frames: Any) -> str:
    try:
        n = int(n_frames)
    except (TypeError, ValueError):
        return "unknown"
    for name, lo, hi in FRAME_BINS:
        if lo <= n <= hi:
            return name
    return "unknown"


def _cell(rows: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [r for r in rows if (r.get("score") or {}).get("correct") is not None]
    n = len(scored)
    k = sum(1 for r in scored if r["score"]["correct"])
    chances = [1 / len(r["options"]) for r in scored if r.get("options")]
    lo, hi = wilson(k, n)
    return {
        "n": n,
        "n_correct": k,
        "accuracy": (k / n) if n else None,
        "ci_low": lo if n else None,
        "ci_high": hi if n else None,
        "chance": (sum(chances) / len(chances)) if chances else 0.25,
    }


def _mcq(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in records if (r.get("score") or {}).get("kind") == "mcq"]


def table(
    runs: list[dict[str, Any]], key: Optional[str]
) -> dict[str, dict[str, dict[str, Any]]]:
    """``{model: {group: cell}}``; ``key`` None means one ``overall`` group.

    Runs without predictions fall back to their summary (no interval, chance 25%).
    """
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for run in runs:
        records = _mcq(run.get("records") or [])
        groups: dict[str, dict[str, Any]] = {}
        if records:
            buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for rec in records:
                if key is None:
                    name = "overall"
                elif key == "frame_bin":
                    name = f"{rec.get('construct') or 'unknown'} × {frame_bin(rec.get('n_frames'))}"
                else:
                    name = str(rec.get(key) or "unknown")
                buckets[name].append(rec)
            groups = {name: _cell(rows) for name, rows in buckets.items()}
        else:
            summary = run.get("summary") or {}
            if key is None:
                block = {
                    "overall": {
                        "n_scored": summary.get("n_mcq"),
                        "n_correct": summary.get("n_mcq_correct"),
                    }
                }
            else:
                block = summary.get(f"by_{key}") or {}
            for name, row in block.items():
                n = int(row.get("n_scored") or 0)
                k = int(row.get("n_correct") or 0)
                lo, hi = wilson(k, n)
                groups[name] = {
                    "n": n,
                    "n_correct": k,
                    "accuracy": (k / n) if n else None,
                    "ci_low": lo if n else None,
                    "ci_high": hi if n else None,
                    "chance": 0.25,
                }
        out[run["model"]] = groups
    return out


def error_modes(runs: list[dict[str, Any]]) -> dict[str, Counter]:
    """Distractor type picked on wrong answers, per model."""
    out: dict[str, Counter] = {}
    for run in runs:
        counts: Counter = Counter()
        for rec in _mcq(run.get("records") or []):
            score = rec["score"]
            if score.get("correct") is False:
                mode = score.get("chosen_mode") or ("unparsed" if not score.get("parse_ok") else "unknown")
                counts[str(mode)] += 1
        out[run["model"]] = counts
    return out


def write_csv(path: Path, data: dict[str, dict[str, dict[str, Any]]], group_name: str) -> Path:
    with path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["model", group_name, "n", "n_correct", "accuracy", "ci_low", "ci_high", "chance"]
        )
        for model, groups in data.items():
            for group in sorted(groups, key=natural_key):
                cell = groups[group]
                writer.writerow(
                    [
                        model,
                        group,
                        cell["n"],
                        cell["n_correct"],
                        _fmt(cell["accuracy"]),
                        _fmt(cell["ci_low"]),
                        _fmt(cell["ci_high"]),
                        _fmt(cell["chance"]),
                    ]
                )
    return path


def _fmt(value: Optional[float]) -> str:
    return "" if value is None else f"{value:.4f}"


# --------------------------------------------------------------------- figures


def _style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(TEXT_MUTED)
    ax.tick_params(colors=TEXT_MUTED, labelcolor=TEXT)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _colors(models: list[str]) -> dict[str, str]:
    return {m: SERIES_COLORS[i % len(SERIES_COLORS)] for i, m in enumerate(models)}


def _pretty(name: str) -> str:
    return name.replace("_", " ")


def _grouped_bars(
    plt,
    path: Path,
    data: dict[str, dict[str, dict[str, Any]]],
    groups: list[str],
    *,
    title: str,
) -> Optional[Path]:
    models = list(data)
    if not groups or not models:
        return None
    colors = _colors(models)
    n_models = len(models)
    width = 0.8 / n_models
    fig, ax = plt.subplots(figsize=(max(8.0, 1.1 * len(groups) * max(1, n_models / 3)), 4.8))
    for i, model in enumerate(models):
        xs, ys, lo, hi = [], [], [], []
        for j, group in enumerate(groups):
            cell = data[model].get(group)
            if not cell or cell["accuracy"] is None:
                continue
            x = j + (i - (n_models - 1) / 2) * width
            xs.append(x)
            ys.append(cell["accuracy"] * 100)
            lo.append((cell["accuracy"] - cell["ci_low"]) * 100)
            hi.append((cell["ci_high"] - cell["accuracy"]) * 100)
        ax.bar(
            xs,
            ys,
            width * 0.92,
            color=colors[model],
            label=model,
            yerr=[lo, hi],
            error_kw={"ecolor": TEXT_MUTED, "elinewidth": 1, "capsize": 2},
        )
    for j, group in enumerate(groups):
        chances = [data[m][group]["chance"] for m in models if group in data[m]]
        if chances:
            c = sum(chances) / len(chances) * 100
            ax.hlines(c, j - 0.45, j + 0.45, colors=CHANCE_COLOR, linestyles="--", linewidth=1.2)
    ax.plot([], [], color=CHANCE_COLOR, linestyle="--", linewidth=1.2, label="chance")
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([_pretty(g) for g in groups], rotation=20, ha="right")
    ax.set_ylim(0, 105)
    ax.set_ylabel("Accuracy (%)", color=TEXT)
    ax.set_title(title, color=TEXT, loc="left", pad=28)
    _style(ax)
    ax.legend(
        frameon=False,
        fontsize=8,
        ncol=n_models + 1,
        loc="lower left",
        bbox_to_anchor=(0, 1.0),
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _overall(plt, path: Path, data: dict[str, dict[str, dict[str, Any]]]) -> Optional[Path]:
    models = [m for m in data if data[m].get("overall", {}).get("accuracy") is not None]
    if not models:
        return None
    colors = _colors(list(data))
    order = sorted(models, key=lambda m: data[m]["overall"]["accuracy"])
    fig, ax = plt.subplots(figsize=(7.5, 0.55 * len(order) + 1.4))
    for y, model in enumerate(order):
        cell = data[model]["overall"]
        acc = cell["accuracy"] * 100
        ax.barh(y, acc, 0.6, color=colors[model])
        ax.errorbar(
            acc,
            y,
            xerr=[[acc - cell["ci_low"] * 100], [cell["ci_high"] * 100 - acc]],
            fmt="none",
            ecolor=TEXT_MUTED,
            elinewidth=1,
            capsize=3,
        )
        ax.text(
            cell["ci_high"] * 100 + 1.5,
            y,
            f"{acc:.1f}%  (n={cell['n']})",
            va="center",
            fontsize=8,
            color=TEXT,
        )
    chance = sum(data[m]["overall"]["chance"] for m in order) / len(order) * 100
    ax.axvline(chance, color=CHANCE_COLOR, linestyle="--", linewidth=1.2)
    ax.text(chance, -0.55, " chance", color=TEXT_MUTED, fontsize=8, va="top")
    ax.set_yticks(range(len(order)), order)
    ax.set_ylim(-0.9, len(order) - 0.5)
    ax.set_xlim(0, 115)
    ax.set_xlabel("MCQ accuracy (%), 95% CI", color=TEXT)
    ax.set_title("Overall MCQ accuracy", color=TEXT, loc="left")
    _style(ax)
    ax.yaxis.grid(False)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _heatmap(
    plt,
    path: Path,
    data: dict[str, dict[str, dict[str, Any]]],
    overall: dict[str, dict[str, dict[str, Any]]],
    groups: list[str],
) -> Optional[Path]:
    from matplotlib.colors import ListedColormap

    models = list(data)
    if not groups or not models:
        return None
    cols = groups + ["overall"]
    grid: list[list[float]] = []
    for model in models:
        row = []
        for g in groups:
            acc = (data[model].get(g) or {}).get("accuracy")
            row.append(math.nan if acc is None else acc * 100)
        acc = (overall.get(model, {}).get("overall") or {}).get("accuracy")
        row.append(math.nan if acc is None else acc * 100)
        grid.append(row)
    cmap = ListedColormap(SEQUENTIAL).with_extremes(bad="#f2f2f2")
    fig, ax = plt.subplots(figsize=(1.25 * len(cols) + 2.5, 0.55 * len(models) + 1.8))
    im = ax.imshow(grid, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    for i, row in enumerate(grid):
        for j, val in enumerate(row):
            if math.isnan(val):
                continue
            ax.text(
                j,
                i,
                f"{val:.0f}",
                ha="center",
                va="center",
                fontsize=9,
                color="white" if val >= 60 else TEXT,
                fontweight="bold" if j == len(cols) - 1 else "normal",
            )
    ax.axvline(len(groups) - 0.5, color="white", linewidth=3)
    ax.set_xticks(range(len(cols)), [_pretty(c) for c in cols], rotation=20, ha="right")
    ax.set_yticks(range(len(models)), models)
    ax.tick_params(length=0, labelcolor=TEXT)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("MCQ accuracy (%) by construct", color=TEXT, loc="left")
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(colors=TEXT_MUTED)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _frames_small_multiples(
    plt,
    path: Path,
    data: dict[str, dict[str, dict[str, Any]]],
    constructs: list[str],
) -> Optional[Path]:
    models = list(data)
    bins = [b[0] for b in FRAME_BINS]
    if not constructs or not models:
        return None
    colors = _colors(models)
    ncols = min(3, len(constructs))
    nrows = math.ceil(len(constructs) / ncols)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(4.2 * ncols, 3.2 * nrows), sharey=True, squeeze=False
    )
    for idx, construct in enumerate(constructs):
        ax = axes[idx // ncols][idx % ncols]
        present = [
            b
            for b in bins
            if any(f"{construct} × {b}" in data[m] for m in models)
        ]
        step = 0.05
        for m_idx, model in enumerate(models):
            offset = (m_idx - (len(models) - 1) / 2) * step
            xs, ys = [], []
            for x, b in enumerate(present):
                cell = data[model].get(f"{construct} × {b}")
                if cell and cell["accuracy"] is not None:
                    xs.append(x + offset)
                    ys.append(cell["accuracy"] * 100)
            ax.plot(xs, ys, marker="o", markersize=5, linewidth=2, color=colors[model], label=model)
        counts = []
        for b in present:
            ns = [data[m][f"{construct} × {b}"]["n"] for m in models if f"{construct} × {b}" in data[m]]
            counts.append(max(ns) if ns else 0)
        ax.set_xticks(range(len(present)), [f"{b}\nn={n}" for b, n in zip(present, counts)], fontsize=8)
        ax.set_xlim(-0.4, max(len(present) - 0.6, 0.4))
        ax.set_ylim(-5, 105)
        ax.set_title(_pretty(construct), color=TEXT, fontsize=10, loc="left")
        _style(ax)
    for idx in range(len(constructs), nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)
    for row in axes:
        row[0].set_ylabel("Accuracy (%)", color=TEXT)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, ncol=min(len(models), 4), loc="lower center")
    fig.suptitle("MCQ accuracy by number of frames shown (binned)", color=TEXT, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _error_modes(plt, path: Path, modes: dict[str, Counter]) -> Optional[Path]:
    models = [m for m in modes if sum(modes[m].values())]
    if not models:
        return None
    totals: Counter = Counter()
    for m in models:
        totals.update(modes[m])
    names = [name for name, _ in totals.most_common()]
    if len(names) > 7:
        keep = names[:6]
        for m in models:
            other = sum(v for k, v in modes[m].items() if k not in keep)
            modes[m] = Counter({k: v for k, v in modes[m].items() if k in keep})
            if other:
                modes[m]["other"] = other
        names = keep + ["other"]
    colors = {n: SERIES_COLORS[i] for i, n in enumerate(names)}
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(models) + 1.9))
    for y, model in enumerate(models):
        total = sum(modes[model].values())
        left = 0.0
        for name in names:
            share = modes[model].get(name, 0) / total * 100
            if share <= 0:
                continue
            ax.barh(y, share, 0.6, left=left, color=colors[name], edgecolor="white", linewidth=1.5)
            if share >= 8:
                ax.text(left + share / 2, y, f"{share:.0f}%", ha="center", va="center", fontsize=8, color="white")
            left += share
        ax.text(101, y, f"{total} wrong", va="center", fontsize=8, color=TEXT_MUTED)
    from matplotlib.patches import Patch

    handles = [Patch(color=colors[name], label=_pretty(name)) for name in names]
    ax.set_yticks(range(len(models)), models)
    ax.set_xlim(0, 112)
    ax.set_xlabel("Share of wrong answers (%)", color=TEXT)
    ax.set_title("Which distractor each model picks when wrong", color=TEXT, loc="left")
    _style(ax)
    ax.yaxis.grid(False)
    ax.legend(
        handles=handles,
        frameon=False,
        fontsize=8,
        ncol=min(len(names), 3),
        loc="upper left",
        bbox_to_anchor=(0, -0.22),
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def write_comparison(runs: list[dict[str, Any]], output_dir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    overall = table(runs, None)
    by_construct = table(runs, "construct")
    by_style = table(runs, "question_style")
    by_frames = table(runs, "frame_bin")
    constructs = sorted({g for groups in by_construct.values() for g in groups}, key=natural_key)
    styles = sorted({g for groups in by_style.values() for g in groups}, key=natural_key)

    written.append(write_csv(output_dir / "comparison_overall.csv", overall, "group"))
    written.append(write_csv(output_dir / "comparison_by_construct.csv", by_construct, "construct"))
    written.append(
        write_csv(output_dir / "comparison_by_construct_x_frames.csv", by_frames, "construct_x_frames")
    )
    written.append(
        write_csv(output_dir / "comparison_by_question_style.csv", by_style, "question_style")
    )

    figures = [
        _overall(plt, output_dir / "compare_overall.png", overall),
        _grouped_bars(
            plt,
            output_dir / "compare_by_construct.png",
            by_construct,
            constructs,
            title="MCQ accuracy by construct (95% CI)",
        ),
        _heatmap(plt, output_dir / "compare_heatmap_construct.png", by_construct, overall, constructs),
        _frames_small_multiples(
            plt, output_dir / "compare_by_construct_x_frames.png", by_frames, constructs
        ),
        _grouped_bars(
            plt,
            output_dir / "compare_by_question_style.png",
            by_style,
            styles,
            title="MCQ accuracy by question style (95% CI)",
        ),
        _error_modes(plt, output_dir / "compare_error_modes.png", error_modes(runs)),
    ]
    written.extend(p for p in figures if p is not None)
    return written
