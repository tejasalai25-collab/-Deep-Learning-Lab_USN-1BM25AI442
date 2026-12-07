# Execution Guide

All commands are run from the repository root with the virtual environment activated
(`.\.venv\Scripts\Activate.ps1`).

## 1. How the code is organised
* `Program_XX_*/program_XX.py` is the **single source of truth** for each program. It is written in
  "percent" format: `# %%` starts a code cell and `# %% [markdown]` starts a markdown cell.
* `Program_XX_*/Program_XX.ipynb` is generated from that script by `tools/build_notebooks.py` and executed
  top-to-bottom by `tools/run_program.py`, so the notebook and the script never diverge and the committed
  notebooks contain the real outputs of the run that produced the saved figures and CSV files.
* `shared/` holds helpers used by every program (seeds/device, data, evaluation, plotting).

## 2. Run modes
Each program reads the environment variable `DL_RUN_MODE`:

| Mode | Purpose | Notes |
|---|---|---|
| `smoke` | seconds to a few minutes; checks that every code path runs | tiny subsets, 1–2 epochs – **results are not meaningful** |
| `demo` (default) | the configuration used for **all reported results** | documented in each program README |
| `full` | larger / longer full-scale experiment | more data/epochs (see the `CONFIGS` dictionary at the top of each script) |

PowerShell:
```powershell
$env:DL_RUN_MODE = "demo"     # or "smoke" / "full"
```
bash / Colab: `export DL_RUN_MODE=demo` (or `%env DL_RUN_MODE=demo` in a notebook).

## 3. Run a program as a script
```powershell
cd Program_01_Gradient_Descent_Optimizers
python program_01.py
```
Figures go to `outputs/*.png`, metrics to `outputs/metrics.csv`.

## 4. Run a program as a notebook
Interactive: `jupyter notebook Program_01.ipynb` (or JupyterLab / VS Code / Colab), then *Run All*.

Headless (rebuilds the notebook from the script and executes it in place):
```powershell
python tools/run_program.py 1
```

## 5. Regenerate the screenshots
After a notebook has been executed:
```powershell
python tools/capture_screenshots.py 1
```
This renders every executed cell tagged `shot:<name>` (code + genuine output) with nbconvert and
photographs it with headless Microsoft Edge / Chrome into `Program_XX_*/screenshots/<name>.png`.

## 6. Batch runs in WSL2 (as used for the reported results)
```bash
PY=/root/dl-venv/bin/python bash tools/run_all.sh smoke 1 2 4 5 6   # script runs on tiny subsets
PY=/root/dl-venv/bin/python bash tools/run_all.sh demo 1 2 4 5 6    # executes the notebooks (reported results)
PY_TF=/root/tf-venv/bin/python bash tools/run_all.sh demo 3          # Program 3: TensorFlow venv + "tf" kernel
/root/dl-venv/bin/python tools/capture_screenshots.py 6              # re-capture screenshots of one program
```
Console logs are written to `logs/program_XX_<mode>.txt` (git-ignored). A smoke run overwrites `outputs/`, so run
`demo` again afterwards if you want the reported figures back.

## 7. Measured run times (demo mode, RTX 3070 Laptop GPU, WSL2)
| Program | Time | Notes |
|---|---|---|
| 1 | ≈ 2 min | |
| 2 | ≈ 3 min | ≈ 5.5 min including the first CIFAR-10 download |
| 3 | ≈ 117 min | TensorFlow, deterministic GPU kernels; 10 trained models (main, depth study, ablations, transfer learning) |
| 4 | ≈ 5 min | |
| 5 | ≈ 1 min | NumPy on CPU |
| 6 | ≈ 10 min | |

All six programs together take about 2.5 hours, most of it Program 3. On a CPU-only machine use `smoke` first, then `demo`
(expect several times longer).

## 8. Program-specific commands
| Program | Command | Datasets downloaded on first run |
|---|---|---|
| 1 | `python tools/run_program.py 1` | Fashion-MNIST (~30 MB, torchvision) |
| 2 | `python tools/run_program.py 2` | rotten_tomatoes, CIFAR-10 (~120 MB, Hugging Face Hub) |
| 3 | `DL_KERNEL=tf python tools/run_program.py 3` (TensorFlow kernel) | CIFAR-10 (~170 MB, `keras.datasets`), MobileNetV2 ImageNet weights (~9 MB) |
| 4 | `python tools/run_program.py 4` | AG News (~30 MB, Hugging Face Hub) |
| 5 | `python tools/run_program.py 5` | Free Spoken Digit Dataset (GitHub zip) |
| 6 | `python tools/run_program.py 6` | IMDB (~85 MB, Hugging Face Hub) |
