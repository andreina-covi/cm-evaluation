# Plots

```bash
python -m cm_evaluation visualize \
  --results "$RESULTS" \
  --output "$FIGURES"
```

`$RESULTS` is the folder your runs were written to, and `$FIGURES` any folder for the plots.

`--results` can be one run folder, a folder with many runs, or several folders. For example, local runs in `$DATA/results` and paid runs in `$RESULTS`:

```bash
python -m cm_evaluation visualize \
  --results "$DATA/results" "$RESULTS" \
  --output "$FIGURES"
```

## Comparing models

When the results contain more than one model, `--output` gets:

| File | Shows |
|---|---|
| `compare_overall.png` | Overall accuracy per model. |
| `compare_by_construct.png` | Accuracy per construct, one bar per model. |
| `compare_heatmap_construct.png` | The same as a table: models × constructs, plus overall. |
| `compare_by_construct_x_frames.png` | One panel per construct: accuracy by number of frames shown. |
| `compare_by_question_style.png` | Concise vs verbose questions. |
| `compare_error_modes.png` | Which wrong option each model picks when it fails. |
| `comparison_*.csv` | The numbers behind each figure. |
| `per_model/<model>/` | Each model's own figures. |

With a single run, only that run's figures are written.

## Reading the figures

- Error bars are 95% confidence intervals. With few items per construct (8 in the pilot) they are wide, so small differences may not be real.
- The dashed line is chance: 1 divided by the number of options (most items have 4; egocentric encoding has 3).
- Frame counts are grouped as 1, 2-4, 5-8, 9-16, 17-32, 33+.

## Which runs are used

- A run with no scored answer (for example, every request failed) is skipped.
- If one model has several runs, the latest is used. Add `--all-runs` to show every run.
