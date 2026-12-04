# Paid models (OpenAI, Anthropic)

Paid models run on the provider's servers. Nothing is downloaded, and every request is billed to your API key.

## Safety

- Nothing is sent unless you add `--allow-paid-api`. Without it, the command only prints what it would send.
- Having a key in the environment never starts a run by itself.
- Never put keys in YAML files, logs or results.

## Install

```bash
pip install -e ".[api]"
```

## API keys

Create `.env.local` in the repository folder. Git ignores this file.

```bash
cat > .env.local <<'EOF'
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...
EOF
chmod 600 .env.local
```

The program does not read this file by itself. Load it in each new terminal:

```bash
set -a; source .env.local; set +a
```

## Choosing the model

Each model has a settings file in `configs/pilot/`. You choose the model with `--config`:

| File | Provider | Model |
|---|---|---|
| `configs/pilot/gpt-6.1-terra.yaml` | OpenAI | gpt-6.1-terra |
| `configs/pilot/gpt-6.2-astra.yaml` | OpenAI | gpt-6.2-astra |
| `configs/pilot/claude-opus-5-5.yaml` | Anthropic | claude-opus-5-5 |
| `configs/pilot/claude-fable-5-2.yaml` | Anthropic | claude-fable-5-2 |

## Choosing the items

Item ids depend on the items each machine has, so create the lists from your own items first. Write them to any folder you like:

```bash
python -m cm_evaluation select-items \
  --items /path/to/items_v3 \
  --output /path/to/lists
```

This writes two files in `/path/to/lists`:

- `selection.json`: 8 items per construct by default (48 for the 6 constructs). Change it with `--per-construct N`, for example `--per-construct 20` for 120 items.
- `smoke_ids.json`: 2 items from that selection, for a quick test: one with a single frame and the one with the most frames.

Within each construct the items are split evenly between concise and verbose questions, keep each question type's share, and mix short and long frame sequences. The same items and the same N always give the same lists; `--seed` changes the draw.

If a construct has fewer than N items, it takes what exists and prints a `short:` line. Add `--strict` to stop instead.

## Where results go

`--results-root` is the folder where runs are written:

```text
<results-root>/<provider>/<model>/run_<date>/
```

To compare paid models with local Qwen runs in one plot, use the same folder as the local runs (`<data-root>/results`).

## Steps

1. Dry run. Nothing is sent, nothing is billed:

   ```bash
   python -m cm_evaluation evaluate \
     --results-root /path/to/results \
     --items /path/to/items_v3 \
     --frames-root /path/to/nav \
     --config configs/pilot/gpt-6.1-terra.yaml \
     --item-ids /path/to/lists/smoke_ids.json
   ```

   It prints the number of items and images it would send.

2. Smoke test with 2 items (a few cents): add `--allow-paid-api` to the same command.

3. Full run. Use `selection.json` and `--allow-paid-api`:

   ```bash
   python -m cm_evaluation evaluate \
     --results-root /path/to/results \
     --items /path/to/items_v3 \
     --frames-root /path/to/nav \
     --config configs/pilot/gpt-6.1-terra.yaml \
     --item-ids /path/to/lists/selection.json \
     --allow-paid-api
   ```

   All four models, one after another:

   ```bash
   for m in gpt-6.1-terra gpt-6.2-astra claude-opus-5-5 claude-fable-5-2; do
     python -m cm_evaluation evaluate \
       --results-root /path/to/results \
       --items /path/to/items_v3 \
       --frames-root /path/to/nav \
       --config configs/pilot/$m.yaml \
       --item-ids /path/to/lists/selection.json \
       --allow-paid-api
   done
   ```

4. Plots:

   ```bash
   python -m cm_evaluation visualize \
     --results /path/to/results \
     --output /path/to/figures
   ```

## Cost

`configs/pilot/cost_estimate.json` has the estimate per model for 48 items (8 per construct): about 1 USD with typical answers, up to about 16 USD if every answer used the full output limit. Cost grows roughly in proportion to the number of items. Prices in `configs/pilot/pricing.yaml` were checked on 2026-11-29; check them again before a large run.

## If a run stops

Run the same command again. Items that already have an answer are not sent again, so they are not billed twice. Failed requests are retried.

Do not add `--no-resume` unless you really want to start over: it sends, and bills, every item again.

A request that timed out and was retried may still be billed by the provider.
