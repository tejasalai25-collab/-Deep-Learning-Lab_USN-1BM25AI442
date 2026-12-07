# Installation Guide

Reported results were produced on **Windows 11 → WSL2 Ubuntu 24.04, Python 3.11.18, PyTorch 2.6.0+cu124, NVIDIA
RTX 3070 Laptop GPU** (see Section 6 for why WSL2 was used).
Every program also runs on CPU (automatic fallback) and on Google Colab.

## 1. Prerequisites
* Python **3.11** (3.10–3.12 should also work)
* Git
* ~3 GB free disk space for the environment (PyTorch CUDA wheels are large) and ~1 GB for datasets
* Optional: an NVIDIA GPU with a recent driver (CUDA 12.x). Without a GPU, programs run on CPU, more slowly.

## 2. Clone and create a virtual environment (Windows PowerShell)
```powershell
git clone https://github.com/tejasalai25-collab/-Deep-Learning-Lab_USN-1BM25AI442.git Deep-Learning-Lab_USN-1BM25AI442
cd Deep-Learning-Lab_USN-1BM25AI442
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Linux / macOS:
```bash
python3.11 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
```

## 3. Install PyTorch
GPU (CUDA 12.4 build, as used for the reported results):
```powershell
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
```
CPU only:
```powershell
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
```

## 4. Install the remaining dependencies
```powershell
pip install -r requirements.txt
```

## 5. Verify
```powershell
python -c "import torch, numpy, datasets, librosa; print(torch.__version__, torch.cuda.is_available())"
```

## 6. Windows with Smart App Control → WSL2 (route used for the reported runs)
On the machine used for this repository, Windows **Smart App Control** blocked the unsigned DLLs of NumPy and PyTorch
("An Application Control policy has blocked this file"), so the native Windows environment could not import them.
All reported runs were therefore executed in **WSL2 Ubuntu 24.04**, which is not affected by that policy and still uses
the Windows NVIDIA driver for CUDA.

```powershell
wsl --install -d Ubuntu-24.04          # once, then reboot
wsl -d Ubuntu-24.04
```
Inside Ubuntu (the repository is visible under `/mnt/<drive>/...`):
```bash
cd "/mnt/d/DEL ggit/Deep-Learning-Lab_USN-1BM25AI442"
bash tools/setup_wsl.sh                # installs uv, Python 3.11, venv at /root/dl-venv, requirements, Jupyter kernel
/root/dl-venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```
**Program 3 (TensorFlow / Keras).** TensorFlow's CUDA wheels pin different cuDNN versions from PyTorch's, so
Program 3 was run from a second environment with its own Jupyter kernel named `tf`:
```bash
uv venv --python 3.11 /root/tf-venv
uv pip install --python /root/tf-venv/bin/python "tensorflow[and-cuda]==2.18.*" numpy pandas matplotlib \
    seaborn scikit-learn jupyter nbconvert ipykernel tabulate
/root/tf-venv/bin/python -m ipykernel install --user --name tf --display-name "Python 3 (TensorFlow)"
```
On Google Colab nothing needs to be installed: open
`Program_03_Residual_CNN_Transfer_Learning/notebooks/Program_3_Residual_CNN_Transfer_Learning.ipynb` and run all cells
(the first cell clones the repository if it is not present).

Set `DL_DATA_DIR` (e.g. `export DL_DATA_DIR=/root/dl-data`) to keep downloaded datasets on the Linux file system,
which is much faster than `/mnt/...`.

## 7. Google Colab
```python
!git clone https://github.com/tejasalai25-collab/-Deep-Learning-Lab_USN-1BM25AI442.git Deep-Learning-Lab_USN-1BM25AI442
%cd Deep-Learning-Lab_USN-1BM25AI442
!pip install -q datasets librosa soundfile tabulate
%cd Program_01_Gradient_Descent_Optimizers
# then open / run Program_01.ipynb, or:  !python program_01.py
```
Colab already ships with PyTorch, NumPy, pandas, Matplotlib, seaborn and scikit-learn.
Select *Runtime → Change runtime type → GPU* for faster training.

## 8. Datasets
No manual download is required: each program downloads its datasets on first use into the
git-ignored `data/` folder, or into `$DL_DATA_DIR` if set (see [dataset_sources.md](dataset_sources.md)).
