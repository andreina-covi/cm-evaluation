# cm-evaluation

Evaluate [cm-benchmark](https://github.com/andreina-covi/cm-benchmark) spatial-cognition items on vision-language models.

Each item is a sequence of first-person frames plus a multiple-choice question. Every run saves the model's answers and the accuracy per construct.

There are two ways to run a model:

| | Local model | Paid model |
|---|---|---|
| Models | Qwen3-VL-8B-Instruct | OpenAI, Anthropic |
| Runs on | your GPU (about 20 GB VRAM) | the provider's API |
| Needs | downloaded weights (about 18 GB) | an API key; each request is billed |
| Full guide | [docs/local-model.md](docs/local-model.md) | [docs/paid-models.md](docs/paid-models.md) |

## Install

Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate
```

Local model (GPU server). Install `torch` and `torchvision` for your CUDA version first ([details](docs/local-model.md#install)):

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

Paid models:

```bash
pip install -e ".[api]"
```

## Run a local model

```bash
# 1. download the weights once (into <data-root>/models/hf)
python -m cm_evaluation download-model --data-root /path/to/eval-data

# 2. evaluate (results go to <data-root>/results)
python -m cm_evaluation evaluate \
  --data-root /path/to/eval-data \
  --items /path/to/items \
  --frames-root /path/to/nav
```

## Run a paid model

Each model has its own settings file in `configs/pilot/`. The API key comes from the environment, and nothing is sent unless you add `--allow-paid-api`.

```bash
export OPENAI_API_KEY=...          # or ANTHROPIC_API_KEY

# 1. pick 8 items per construct from your items (--per-construct N to change it)
python -m cm_evaluation select-items --items /path/to/items --output /path/to/lists

# 2. evaluate
python -m cm_evaluation evaluate \
  --results-root /path/to/results \
  --items /path/to/items \
  --frames-root /path/to/nav \
  --config configs/pilot/gpt-6.1-terra.yaml \
  --item-ids /path/to/lists/selection.json \
  --allow-paid-api
```

Run it once without `--allow-paid-api` first: it shows what would be sent and costs nothing.

## Plots

```bash
python -m cm_evaluation visualize \
  --results /path/to/results \
  --output /path/to/figures
```

With several models in the results folder, this compares them by construct. See [docs/plots.md](docs/plots.md).

## More

- [docs/local-model.md](docs/local-model.md): GPU setup, precision for older GPUs, smoke test.
- [docs/paid-models.md](docs/paid-models.md): API keys, the pilot, costs, step by step.
- [docs/evaluate-options.md](docs/evaluate-options.md): choosing items, resuming runs, output files.
- [docs/plots.md](docs/plots.md): what each figure shows.

## Tests

```bash
pytest tests/ -q
```

Tests never call a real API: keys are removed and network access is blocked.
