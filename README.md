# cm-evaluation

Evaluate [cm-benchmark](https://github.com/andreina-covi/cm-benchmark) spatial-cognition items on vision-language models.

Items are sequential first-person frames plus a question. Supported backends: **Qwen3-VL** (local), **OpenAI** (Responses API), and **Anthropic** (Messages API). Classes 1–3 and class-4 route/survey multiple-choice items are letter-matched. Class-4 free-action diagnostics (`diagnostic_subset: free_action`) are replayed on the nav graph (success / SPL / nDTW / SDTW) and reported separately. Each run writes predictions JSONL and accuracy per construct.

Qwen3-VL-8B-Instruct needs about 18 GB of disk and 20 GB of VRAM in 16-bit precision. `configs/eval.yaml` loads it as `dtype: float16`, which works on older GPUs without bfloat16 support (V100, T4); on Ampere or newer GPUs `dtype: auto` uses the checkpoint's bfloat16, which is less prone to overflow. Both take the same memory. API providers need the matching extra and an environment key (`OPENAI_API_KEY` or `ANTHROPIC_API_KEY`). Do not put keys in YAML, logs, or prediction files.

Paid requests are opt-in. With an `openai` or `anthropic` provider, `smoke` and `evaluate` stop before creating a client and print what they would send, unless you pass `--allow-paid-api`. An exported key alone never starts a run. The program does not read `.env.local`; load it yourself when you want to use it:

```bash
set -a; source .env.local; set +a
```

## Setup

Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Local Qwen on a GPU server. Install `torch` and `torchvision` together from the PyTorch index that matches the driver's CUDA version (shown by `nvidia-smi`; older GPUs may need an older CUDA build). Qwen3-VL's processor does not load without `torchvision`. Then `requirements.txt` installs this package with the `local` and `dev` extras:

```bash
nvidia-smi
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124   # use the matching cuXXX
pip install -r requirements.txt
```

`torch` and `torchvision` are not listed as dependencies on purpose, so pip never replaces the CUDA build with a mismatched one. The server also needs access to GitHub, because `cm-benchmark` installs from its git repository.

Commercial APIs:

```bash
pip install -e ".[openai]"      # or ".[anthropic]" or ".[api]"
```

`transformers>=4.57` is required only for Qwen3-VL. For live cm-benchmark protocol edits:

```bash
pip install -e /path/to/cm-benchmark
```

## Commands

`--data-root` is the directory for local model weights (`models/hf/`) and, by default, run outputs (`results/`). It is required for local models only. API models download nothing: give them `--data-root` or just `--results-root` (where runs are written). `--results-root` also overrides `<data-root>/results` for local runs. `--items` is the cm-benchmark `generate_items` output. `--frames-root` is the episode image root. Provider defaults to `local` / Qwen3-VL-8B-Instruct.

```bash
python -m cm_evaluation print-paths \
  --data-root /path/to/eval-data

python -m cm_evaluation download-model \
  --data-root /path/to/eval-data

python -m cm_evaluation smoke \
  --data-root /path/to/eval-data \
  --images /path/to/episode/images/img_0.png /path/to/episode/images/img_1.png \
  --question "Where is the Window relative to you right now?"

python -m cm_evaluation evaluate \
  --data-root /path/to/eval-data \
  --items /path/to/items \
  --frames-root /path/to/navigation \
  --per-cell 2

python -m cm_evaluation evaluate \
  --data-root /path/to/eval-data \
  --items /path/to/items \
  --frames-root /path/to/navigation \
  --provider openai \
  --model-id "$OPENAI_MODEL_ID" \
  --allow-paid-api

python -m cm_evaluation evaluate \
  --data-root /path/to/eval-data \
  --items /path/to/items \
  --frames-root /path/to/navigation \
  --provider anthropic \
  --model-id "$ANTHROPIC_MODEL_ID" \
  --allow-paid-api

python -m cm_evaluation evaluate \
  --data-root /path/to/eval-data \
  --items /path/to/items \
  --frames-root /path/to/navigation \
  --include-class4

python -m cm_evaluation visualize \
  --results /path/to/results \
  --output /path/to/figures

# compare local Qwen runs with the API pilot
python -m cm_evaluation visualize \
  --results /path/to/eval-data/results /path/to/pilot/results \
  --output /path/to/figures/comparison
```

`visualize` takes one run folder or a parent of several (for example `<data-root>/results`, or the local and API results folders together). With one run it writes that run's figures. With several models it writes the comparison at the top of `--output` and each model's own figures under `per_model/<model>/`:

- `compare_overall.png`: overall MCQ accuracy per model.
- `compare_by_construct.png` and `compare_heatmap_construct.png`: accuracy by construct, as grouped bars and as a model × construct table with an overall column.
- `compare_by_construct_x_frames.png`: one panel per construct, accuracy against the number of frames shown (binned 1, 2-4, 5-8, 9-16, 17-32, 33+).
- `compare_by_question_style.png`: concise vs verbose.
- `compare_error_modes.png`: which distractor type each model picks when it is wrong.
- `comparison_*.csv`: the numbers behind each figure (n, correct, accuracy, 95% Wilson interval, chance).

Error bars are 95% Wilson intervals; with 8 items per construct they are wide, so read small differences with care. Chance is `1 / number of options` averaged over each cell's items (egocentric items have 3 options). Runs with no scored answer are skipped. When a model has several usable runs the latest is used; `--all-runs` keeps every run as its own series.

Frame selection is `all` (every original frame, original order). Other strategies are not enabled. Each item is one independent request; there is no chat history across items.

Class-4 items with options (`route_knowledge` route questions, and survey items when they have options) are included with the other multiple-choice items and letter-matched. `--include-class4` adds the free-action diagnostic (`context.diagnostic_subset: free_action`, empty options). That subset needs `context.nav_graph_path` (resolved against `--frames-root` when relative) and is reported under `free_action` in `summary.json`, not as a letter score.

`--per-cell N` reads every matching item, then keeps up to N for each construct and each frame count (`len(image_paths)`). One command covers every cell. The run prints the cells before inference. `--constructs` and `--frame-budget`, when set, narrow the pool first. `--limit`, if set as well, caps the total after that selection and can drop later cells. Omit `--per-cell` to score every matching item. `summary.json` reports the same split as `by_construct_x_n_frames`.

`--config PATH` replaces `configs/eval.yaml` for that run; the file must exist. `--item-ids PATH` runs exactly the ids in a JSON list (or an object with `item_ids`), in that order. It cannot be combined with `--per-cell`. `--limit` keeps the first N of the list. Free-action ids also need `--include-class4`.

`--frame-budget N` keeps items whose `frame_budgets` list contains `N` (cm-benchmark `frames.budgets` variants of the same `frame_group_id`). Items without a budget list are always kept. Omit the flag to score every variant. It still applies before `--per-cell`.

`summary.json` also stores cm-benchmark breakdowns when the installed `cm_benchmark.evaluation.score` provides them: `swm` (heading_change vs recall_count, including the count majority baseline), `rotation`, `route_mc`, and `distractors`.

```text
<data-root>/
  models/hf/                              # local model cache
  results/<provider>/<model>/run_*/       # (or --results-root) predictions.jsonl, summary.json, by_construct.csv, by_construct_x_n_frames.csv
```

Interrupted runs resume from `predictions.jsonl`. Successful items are not repeated. Failed API calls are retried on the next start. Truncated answers are scored and not repeated. `--run-dir` must match provider, backend, model_id, frame budget, `--per-cell`, the `--item-ids` selection, and thinking/effort settings. `--no-resume` skips that check and sends (and bills) every item again.

API decoding is not claimed to be deterministic even when sampling is off.

## Pilot

`configs/pilot/` holds one YAML per API model, the fixed 48-item multiple-choice subset (`selection.json`), a two-item smoke list (`smoke_ids.json`), prices (`pricing.yaml`), and the estimate (`cost_estimate.json`, whose `total_usd_at_cap` assumes every answer uses the full output cap). Prices were checked on 2026-11-29; check them again before a run. Item ids come from `Round2/val/step6/items_v3`.

Without `--allow-paid-api` this shows the workload and sends nothing:

```bash
python -m cm_evaluation evaluate \
  --results-root /path/to/results \
  --items /path/to/items_v3 \
  --frames-root /path/to/navigation \
  --config configs/pilot/gpt-6.1-terra.yaml \
  --item-ids configs/pilot/smoke_ids.json
```

Use the same `--results-root` as `<data-root>/results` of your local runs if you want one `visualize` call to compare them.

Add `--allow-paid-api` to run it, then use `selection.json` for the full pilot. A retried request that timed out may still be billed by the provider.

## Tests

```bash
pytest tests/ -q
```

Tests mock provider SDKs and consume no tokens. `tests/conftest.py` removes API keys from the environment and blocks network connections for every test, so a missed mock fails instead of sending a request.
