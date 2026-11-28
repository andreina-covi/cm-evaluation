# cm-evaluation

Evaluate [cm-benchmark](https://github.com/andreina-covi/cm-benchmark) spatial-cognition items on vision-language models.

Items are sequential first-person frames plus a question. Supported backends: **Qwen3-VL** (local), **OpenAI** (Responses API), and **Anthropic** (Messages API). Classes 1–3 and class-4 route/survey multiple-choice items are letter-matched. Class-4 free-action diagnostics (`diagnostic_subset: free_action`) are replayed on the nav graph (success / SPL / nDTW / SDTW) and reported separately. Each run writes predictions JSONL and accuracy per construct.

Qwen3-VL-8B-Instruct needs about 18 GB of disk and 20 GB of VRAM (BF16). API providers need the matching extra and an environment key (`OPENAI_API_KEY` or `ANTHROPIC_API_KEY`). Do not put keys in YAML, logs, or prediction files.

## Setup

Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Local Qwen (install a CUDA-matched `torch` first):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -e ".[local]"
```

Commercial APIs:

```bash
pip install -e ".[openai]"      # or ".[anthropic]" or ".[api]"
```

`transformers>=4.57` is required only for Qwen3-VL. For live cm-benchmark protocol edits:

```bash
pip install -e /path/to/cm-benchmark
```

## Commands

`--data-root` is the directory for model weights (local) and run outputs. `--items` is the cm-benchmark `generate_items` output. `--frames-root` is the episode image root. Provider defaults to `local` / Qwen3-VL-8B-Instruct.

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
  --limit 4 \
  --constructs egocentric_encoding invisible_displacement

python -m cm_evaluation evaluate \
  --data-root /path/to/eval-data \
  --items /path/to/items \
  --frames-root /path/to/navigation \
  --provider openai \
  --model-id "$OPENAI_MODEL_ID"

python -m cm_evaluation evaluate \
  --data-root /path/to/eval-data \
  --items /path/to/items \
  --frames-root /path/to/navigation \
  --provider anthropic \
  --model-id "$ANTHROPIC_MODEL_ID"

python -m cm_evaluation evaluate \
  --data-root /path/to/eval-data \
  --items /path/to/items \
  --frames-root /path/to/navigation \
  --include-class4

python -m cm_evaluation visualize \
  --results /path/to/results \
  --output /path/to/figures
```

Frame selection is `all` (every original frame, original order). Other strategies are not enabled. Each item is one independent request; there is no chat history across items.

`--include-class4` includes `route_knowledge` and `survey_based_route_planning`. Items with options are scored as MCQ (same letter match as classes 1–3). The free-action subset (`context.diagnostic_subset: free_action`) needs `context.nav_graph_path` (resolved against `--frames-root` when relative) and is reported under `free_action` in `summary.json`, not as a letter score.

`--frame-budget N` keeps items whose `frame_budgets` list contains `N` (cm-benchmark `frames.budgets` variants of the same `frame_group_id`). Items without a budget list are always kept. Omit the flag to score every variant.

`summary.json` also stores cm-benchmark breakdowns when the installed `cm_benchmark.evaluation.score` provides them: `swm` (heading_change vs recall_count, including the count majority baseline), `rotation`, `route_mc`, and `distractors`.

```text
<data-root>/
  models/hf/                              # local model cache
  results/<provider>/<model>/run_*/       # predictions.jsonl, summary.json, by_construct.csv
```

Interrupted runs resume from `predictions.jsonl`. Successful items are not repeated. Failed API calls are retried on the next start. `--run-dir` must match provider, backend, and model_id.

API decoding is not claimed to be deterministic even when sampling is off.

## Tests

```bash
pytest tests/ -q
```

Automated tests mock provider SDKs. They do not make paid API calls.
