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

- `configs/pilot/smoke_ids.json`: 2 items, for a quick test.
- `configs/pilot/selection.json`: the 48-item pilot (8 per construct).

These lists use item ids from `Round2/val/step6/items_v3`. If your items were generated elsewhere (for example on a server), create new lists from those items:

```bash
python -m cm_evaluation select-items \
  --items /path/to/items_v3 \
  --output configs/pilot/server
```

This writes `configs/pilot/server/selection.json` and `configs/pilot/server/smoke_ids.json`, using the same rules and seed as the original pilot:

- `selection.json`: 8 items per construct (10 for egocentric encoding, so 50 in total), half concise and half verbose, mixing short and long frame sequences. The original pilot has 48 because two items were removed by hand.
- `smoke_ids.json`: 2 items from that selection: one with a single frame and the one with the most frames.

The same items always give the same lists. If some construct has fewer items than needed, it takes what exists and prints a `short:` line; add `--strict` to stop instead. Then use `--item-ids configs/pilot/server/smoke_ids.json` (or `selection.json`) in the steps below.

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
     --item-ids configs/pilot/smoke_ids.json
   ```

   It prints the number of items and images it would send.

2. Smoke test with 2 items (a few cents): add `--allow-paid-api` to the same command.

3. Full pilot with 48 items. Use `selection.json` and `--allow-paid-api`:

   ```bash
   python -m cm_evaluation evaluate \
     --results-root /path/to/results \
     --items /path/to/items_v3 \
     --frames-root /path/to/nav \
     --config configs/pilot/gpt-6.1-terra.yaml \
     --item-ids configs/pilot/selection.json \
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
       --item-ids configs/pilot/selection.json \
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

`configs/pilot/cost_estimate.json` has the estimate per model for the 48-item pilot: about 1 USD with typical answers, up to about 16 USD if every answer used the full output limit. Prices in `configs/pilot/pricing.yaml` were checked on 2026-11-29; check them again before a large run.

## If a run stops

Run the same command again. Items that already have an answer are not sent again, so they are not billed twice. Failed requests are retried.

Do not add `--no-resume` unless you really want to start over: it sends, and bills, every item again.

A request that timed out and was retried may still be billed by the provider.
