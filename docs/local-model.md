# Local model (Qwen3-VL)

The local model runs on your own GPU. It needs no API key and costs nothing per request.

- Model: `Qwen/Qwen3-VL-8B-Instruct` (set in `configs/eval.yaml`)
- Disk: about 18 GB for the weights
- GPU memory: about 20 GB

## Install

1. Check the GPU and the CUDA version of its driver:

   ```bash
   nvidia-smi
   ```

2. Install `torch` and `torchvision` together, from the PyTorch index that matches that CUDA version. Change `cu124` if needed (for example `cu118`, `cu121`). Older GPUs may need an older build; see [previous PyTorch versions](https://pytorch.org/get-started/previous-versions/).

   ```bash
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
   ```

   Qwen3-VL does not load without `torchvision`.

3. Install this package:

   ```bash
   pip install -r requirements.txt
   ```

   `cm-benchmark` is installed from GitHub, so the machine needs access to it.

## Precision on older GPUs

`configs/eval.yaml` sets `dtype: float16`. This works on older GPUs (V100, T4, P100).

On newer GPUs (RTX 30xx, A100 or later) you can use `dtype: auto`. It loads the model in bfloat16, which is a little more robust. Both use the same memory.

## The data root

`--data-root` is one folder that holds everything for local runs:

```text
<data-root>/
  models/hf/      # downloaded weights
  results/        # run outputs
```

## Steps

1. Download the weights once. It refuses to start if the disk has less than 25 GB free.

   ```bash
   python -m cm_evaluation download-model --data-root /path/to/eval-data
   ```

2. Quick check with one question and two frames:

   ```bash
   python -m cm_evaluation smoke \
     --data-root /path/to/eval-data \
     --images /path/to/nav/<episode>/images/img_0.png /path/to/nav/<episode>/images/img_1.png \
     --question "Where is the Window relative to you right now?"
   ```

3. Evaluate. `--items` is the cm-benchmark items folder; `--frames-root` is the folder that holds the episode images.

   ```bash
   python -m cm_evaluation evaluate \
     --data-root /path/to/eval-data \
     --items /path/to/items \
     --frames-root /path/to/nav
   ```

   To try a small sample first, add `--per-cell 2` (two items for each construct and frame count). Other ways to choose items are in [evaluate-options.md](evaluate-options.md).

4. Make the plots:

   ```bash
   python -m cm_evaluation visualize \
     --results /path/to/eval-data/results \
     --output /path/to/eval-data/figures
   ```

## Long runs on a server

Start the run inside `tmux` or `screen` so it keeps going if the SSH connection drops. If it stops anyway, run the same command again: it continues where it left off.
