# evaluate: options and outputs

These options work the same for local and paid models.

## Paths

| Option | Meaning |
|---|---|
| `--items PATH` | cm-benchmark items: a JSON file, a scene folder, or a folder of scenes. |
| `--frames-root PATH` | Folder with the episode images. |
| `--data-root PATH` | Local models: where weights and results are stored. Required for local models. |
| `--results-root PATH` | Where runs are written. Enough on its own for paid models. Default: `<data-root>/results` (the `results` folder inside `--data-root`). |
| `--config PATH` | Model settings file. Default: `configs/eval.yaml` (local Qwen). |

## Choosing items

Without any of these options, every item under `--items` is evaluated.

| Option | What it does |
|---|---|
| `--per-cell N` | Keeps up to N items for each construct and each frame count. Prints the selection before running. |
| `--item-ids FILE` | Runs exactly the ids in a JSON list, in that order. Cannot be combined with `--per-cell`. Create such lists with `select-items` ([paid-models.md](paid-models.md#choosing-the-items)). |
| `--constructs A B` | Only these constructs, for example `perspective_taking spatial_updating`. |
| `--frame-budget N` | Only items whose frame budget list includes N. |
| `--limit N` | At most N items, applied last. |
| `--include-class4` | Adds the class-4 free-action items (navigation replay, reported apart from accuracy). |

Constructs: `egocentric_encoding`, `invisible_displacement`, `perspective_taking`, `route_knowledge`, `spatial_updating`, `spatial_working_memory`.

## Output files

Each run creates `<results-root>/<provider>/<model>/run_<date>/` with:

| File | Content |
|---|---|
| `config.json` | Settings used for the run. |
| `predictions.jsonl` | One line per item: question data, the model's answer and its score. |
| `summary.json` | Accuracy overall, per construct, per construct × frames, per question style, and more. |
| `by_construct.csv` | Accuracy per construct. |
| `by_construct_x_n_frames.csv` | Accuracy per construct and number of frames. |

## Resuming

If a run stops, run the same command again. It continues from `predictions.jsonl`: answered items are skipped and failed ones are retried.

To continue a specific run, pass `--run-dir <run folder>`. The model, settings and item selection must match the original run. `--no-resume` starts again from zero (and, for paid models, bills every item again).

## Notes

- All frames of an item are sent, in their original order.
- Each item is a separate request. The model does not see earlier items.
- Paid APIs may give slightly different answers on a repeated run.
