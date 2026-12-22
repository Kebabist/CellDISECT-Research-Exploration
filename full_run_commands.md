# Full run commands: notebooks 02 and 03, tag `full`, in tmux

Status: 2026-12-21, updated 2026-12-22. These commands were run on the Linux machine on 2026-12-21 with user approval: notebook 02 early stop at epoch 570, 4,579.95 s, 8.03 s/epoch, `saved: true`, `gpu_memory_fraction: 0.5`, `jax_platform: "cpu"`; notebook 03 loaded the checkpoint and wrote all tables and figures. Keep this file for a rerun.
Only start a new full run after the user approves it (the pilot projected 2 h 13 min as an upper bound, about 1 h 16 min with early stopping at epoch 568; the actual run took 1 h 16 min).

## 1. Check the code and the env (outside tmux)

```bash
cd ~/work/CellDISECT-Research-Exploration
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate celldisect
git log --oneline -1                      # expect the newest commit on main
which python                              # expect .../envs/celldisect/bin/python
python tools/verify_env.py                # expect "ok": true
nvidia-smi                                # check free VRAM
free -h                                   # check free RAM
```

Keep about 2 GB VRAM and 8 GB RAM free for the desktop.

Check for an old full checkpoint. Notebook 02 loads it instead of training if it exists.

```bash
ls checkpoints/full/notebook02_norman 2>/dev/null && echo "OLD CHECKPOINT FOUND" || echo "no old full checkpoint"
```

If you see `OLD CHECKPOINT FOUND` and it holds an old or incomplete model, remove it: `rm -rf checkpoints/full/notebook02_norman`.

## 2. Start the full run inside tmux

```bash
tmux new -s celldisect_full
```

Inside tmux:

```bash
cd ~/work/CellDISECT-Research-Exploration
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate celldisect
export CELLDISECT_RUN_TAG=full
export CELLDISECT_MAX_EPOCHS=1000
export CELLDISECT_GPU_MEMORY_FRACTION=0.5
export CELLDISECT_CPU_THREADS=4
mkdir -p logs
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=86400 notebooks/02_perturbation_prediction_tutorial.ipynb 2>&1 | tee logs/full_notebook02.log
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=86400 notebooks/03_independent_analysis.ipynb 2>&1 | tee logs/full_notebook03.log
```

- `0.5` and `4` are the default caps. You can omit those two lines.
- Notebook 03 needs the model and metrics from notebook 02. Run it only after notebook 02 finishes.

Detach from tmux: press `Ctrl+B`, then `D`. The run keeps going.
Reattach: `tmux attach -t celldisect_full`.

## 3. Monitor in a second terminal (or SSH session)

GPU memory and use, every 5 s:

```bash
nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv -l 5
```

Or `watch -n 5 nvidia-smi`.

CPU and RAM:

```bash
watch -n 5 free -h
top -u "$USER"          # press q to quit
```

Python processes (CPU %, memory %, elapsed time):

```bash
watch -n 5 "ps -o pid,pcpu,pmem,etime,cmd -C python"
```

Run progress:

```bash
ls -l logs/full_notebook02.log      # grows while it runs
tail -n 20 logs/full_notebook02.log
```

Expected memory use: about 50% of VRAM at most (about 5.8 GB on the 11.7 GB GTX 1080 Ti). Keep about 2 GB VRAM free for the desktop.

## 4. After the run

```bash
tmux attach -t celldisect_full
cat results/tables/runs/full/notebook02_train_info.json
ls results/tables/runs/full/ results/figures/runs/full/
```

Look for `epochs_run`, `elapsed_seconds`, `seconds_per_epoch`, `saved: true`, `gpu_memory_fraction: 0.5`, `jax_platform: "cpu"`. Check that `results/tables/runs/full/notebook03_effect_size.csv` exists.

If training stops with CUDA out of memory: close other GPU apps. If the desktop has enough free VRAM, raise the cap and rerun:

```bash
export CELLDISECT_GPU_MEMORY_FRACTION=0.7
```

If notebook 02 must retrain, delete `checkpoints/full/notebook02_norman` first.
