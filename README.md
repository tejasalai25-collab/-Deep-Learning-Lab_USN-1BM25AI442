# Deep Learning Lab – Self-Learning Continuous Evaluation Programs

| | |
|---|---|
| **Student** | Tejas Alai |
| **USN** | 1BM25AI442 |
| **Programme** | Third Year B.E., Artificial Intelligence and Machine Learning |
| **Institution** | BMS College of Engineering, Bengaluru |
| **Subject** | Deep Learning – Self-Learning Component (Continuous Evaluation) |

## Overview
This repository contains the implementations, executed notebooks, measured results, figures, execution screenshots and
reports of the Deep Learning self-learning programs. Every program has a percent-format Python script (`program_XX.py`,
the single source of truth), the notebook generated from it and **executed end-to-end** (`Program_XX.ipynb`, outputs
included), an `outputs/` folder with figures and `metrics.csv`, a `screenshots/` folder with images of the executed
notebook cells, and a `README.md` report with the 12 standard sections (Aim … Conclusion).

All numbers in this repository come from the **demo** runs stored in the notebooks (seed 42, one run per configuration
unless stated). They are not results of the larger **full** configuration, which is available but was not run.

## Contents

| # | Program | Main topics | Dataset(s) | Status |
|---|---|---|---|---|
| 1 | [Gradient Descent, Optimizers and Regularization](Program_01_Gradient_Descent_Optimizers) | batch / stochastic / mini-batch GD, SGD, Momentum, Nesterov, RMSprop, Adam, AdamW, LR schedules, L2, dropout, augmentation, early stopping, plain vs residual MLP | synthetic regression, Fashion-MNIST | ✅ executed |
| 2 | [Hugging Face, NumPy Convolution and CNN](Program_02_HuggingFace_CNN) | Hub API, `datasets`, model cards, NumPy convolution / max pooling, kernel–stride–padding, CIFAR-10 CNN | Rotten Tomatoes, CIFAR-10 | ✅ executed |
| 3 | [Residual CNNs, Transfer Learning and Grad-CAM](Program_03_Residual_CNN_Transfer_Learning) | plain vs residual CNN (identity + 1×1 projection shortcuts), depth study, data augmentation and batch-norm ablation, MobileNetV2 frozen vs partial fine-tuning, feature maps, Grad-CAM (**TensorFlow / Keras**) | CIFAR-10 subset | ✅ executed |
| 4 | [Multi-Kernel 1D CNN for AG News](Program_04_MultiKernel_CNN_AGNews) | text preprocessing, mean-pooled baseline, multi-kernel CNN with masking, character–word fusion extension, ablation, typo robustness | AG News | ✅ executed |
| 5 | [NumPy RNN, BPTT and MFCC Classification](Program_05_RNN_BPTT_MFCC) | RNN forward pass and BPTT in NumPy, gradient checking, hidden-state visualisation, MFCC features, spoken-digit classification | Free Spoken Digit Dataset | ✅ executed |
| 6 | [SimpleRNN, LSTM and GRU](Program_06_RNN_LSTM_GRU) | memory task, vanishing / exploding gradients, gradient clipping, masking, stacked and bidirectional RNNs, sentiment classification | synthetic memory task, IMDB | ✅ executed |

## Technology Stack
Python 3.11 · PyTorch 2.6 (CUDA 12.4) · torchvision · TensorFlow 2.18 / Keras 3 (Program 3) · NumPy · pandas · scikit-learn · Matplotlib · seaborn ·
Hugging Face `datasets` and `huggingface_hub` · Librosa · Jupyter / nbconvert. Hardware used for the reported runs:
NVIDIA RTX 3070 Laptop GPU under WSL2 Ubuntu 24.04 (Program 5 runs on the CPU).

## Installation
```powershell
git clone https://github.com/tejasalai25-collab/-Deep-Learning-Lab_USN-1BM25AI442.git Deep-Learning-Lab_USN-1BM25AI442
cd Deep-Learning-Lab_USN-1BM25AI442
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
On Windows machines where Smart App Control blocks NumPy/PyTorch DLLs, use WSL2 (`bash tools/setup_wsl.sh`). Details:
[docs/installation_guide.md](docs/installation_guide.md).

## Execution
```powershell
cd Program_01_Gradient_Descent_Optimizers
python program_01.py                 # script run (demo mode by default)
```
or open `Program_XX.ipynb` in Jupyter. Run modes are selected with the `DL_RUN_MODE` environment variable:

| Mode | Purpose |
|---|---|
| `smoke` | seconds-long check that the code runs end-to-end on tiny subsets; results are meaningless |
| `demo` (default) | the configuration whose results are reported in this repository |
| `full` | larger data / more epochs; provided, **not executed** for this submission |

Batch execution, notebook regeneration and screenshot capture: [docs/execution_guide.md](docs/execution_guide.md).

## Datasets
All datasets are public and downloaded automatically on first run (nothing is committed to the repository):
Fashion-MNIST (torchvision), Rotten Tomatoes, CIFAR-10, AG News and IMDB (Hugging Face Hub), Free Spoken Digit Dataset
(GitHub). Sources, licences and splits: [docs/dataset_sources.md](docs/dataset_sources.md). The experimental protocol
(seeds, splits, model selection on validation data only) is described in
[docs/experimental_methodology.md](docs/experimental_methodology.md).

## Results Summary (demo runs, seed 42)

**Program 1 – Optimizers and regularization (Fashion-MNIST subset, MLP)**

| Experiment | Result |
|---|---|
| Gradient descent on linear regression (final MSE; optimum 0.2579) | batch 0.2579 (50 updates), mini-batch 0.2582 (800), stochastic 0.2611 (25,000) |
| Best optimizer / schedule (validation) | AdamW + cosine: val 0.8740, test 0.8665 (worst: SGD constant LR, val 0.8363) |
| Regularization (test accuracy) | baseline 0.8149, dropout 0.8172, L2 0.7999, augmentation 0.8163, combined 0.7945 |
| Plain vs residual MLP, depth 8 / 24 | 0.7489 vs 0.8502 / 0.1000 (did not train) vs 0.8554 |

**Program 2 – CIFAR-10 CNN:** test accuracy **0.8386**, macro F1 0.8382, 666,538 parameters, 25 epochs (131 s).

**Program 3 – Residual CNNs and transfer learning (CIFAR-10, 2,000 test images)**

| Metric | Plain CNN | Residual CNN | MobileNetV2 frozen | MobileNetV2 fine-tuned |
|---|---|---|---|---|
| Test accuracy | 0.7365 | 0.7360 | 0.7845 | **0.8235** |
| Macro F1 | 0.7308 | 0.7290 | 0.7825 | **0.8218** |
| Trainable parameters | 948,266 | 958,890 | 12,810 | 1,676,170 |
| Training time | 526 s | 594 s | 261 s | 668 s |

At 25 convolutional layers the residual CNN beat the plain one (0.6670 vs 0.6405); data augmentation cut the
train–validation gap from ≈ 0.30 to ≈ 0.08, and batch normalisation added 3.8–6.9 points.

**Program 4 – AG News (7,600 test articles)**

| Model | Accuracy | Macro F1 | Accuracy with typos |
|---|---|---|---|
| Mean-pooled baseline | **0.9147** | 0.9147 | 0.9076 |
| Multi-kernel CNN | 0.9109 | 0.9108 | 0.9016 |
| CNN + char–word fusion (extension) | 0.9146 | 0.9144 | **0.9086** |
| Character CNN only | 0.8893 | 0.8894 | 0.8842 |

**Program 5 – NumPy RNN:** all BPTT gradients agree with finite differences (max relative error ≈ 1e-9); spoken-digit
test accuracy **0.8833** (macro F1 0.8835) on 300 recordings.

**Program 6 – Recurrent architectures**

| Experiment | SimpleRNN | LSTM | GRU |
|---|---|---|---|
| Memory task, T = 30 (test acc.) | 0.2055 | **1.0000** | **1.0000** |
| Memory task, T = 100 (test acc.) | 0.13 | 0.12 | 0.12 (all at chance) |
| ‖∂L/∂h₁‖ / ‖∂L/∂h₁₀₀‖ after training | 8.8e-8 | 7.4e-5 | 9.4e-5 |
| IMDB test accuracy | 0.7755 | 0.8515 | 0.8643 |

Stacked LSTM: 0.8750 (best IMDB model), bidirectional LSTM: 0.8482. Gradient clipping kept a divergence-prone SimpleRNN
stable in all three seeds (final loss 0.63–0.89 vs 1.49–9.23 without clipping).

Each program README contains the full tables, the figures and an honest discussion, including results that did not go as
expected (e.g. the CNN not beating the bag-of-words baseline on AG News, no architecture solving the memory task at T ≥ 60).

## Screenshots
Screenshots are rendered from the cells of the executed notebooks (no hand-made images). A selection:

| | |
|---|---|
| ![P1](Program_01_Gradient_Descent_Optimizers/screenshots/program_01_optimizer_results.png) | ![P2](Program_02_HuggingFace_CNN/screenshots/program_02_evaluation.png) |
| Program 1 – optimizer results | Program 2 – CNN evaluation |
| ![P4](Program_04_MultiKernel_CNN_AGNews/screenshots/program_04_ablation.png) | ![P5](Program_05_RNN_BPTT_MFCC/screenshots/program_05_gradient_check.png) |
| Program 4 – ablation | Program 5 – gradient check |
| ![P3](Program_03_Residual_CNN_Transfer_Learning/results/gradcam/gradcam_comparison.png) | ![P3b](Program_03_Residual_CNN_Transfer_Learning/screenshots/program_03_final_comparison.png) |
| Program 3 – Grad-CAM comparison | Program 3 – consolidated comparison |
| ![P6](Program_06_RNN_LSTM_GRU/screenshots/program_06_memory_task.png) | ![P6b](Program_06_RNN_LSTM_GRU/screenshots/program_06_model_comparison.png) |
| Program 6 – memory task | Program 6 – IMDB model comparison |

## Repository Structure
```
Deep-Learning-Lab_USN-1BM25AI442/
├── README.md                     this file
├── requirements.txt              pinned dependencies
├── LICENSE                       MIT
├── docs/                         installation, execution, datasets, methodology
├── shared/                       environment, data, evaluation and plotting utilities
├── tools/                        notebook builder/runner, screenshot capture, WSL setup, batch runner
├── Program_01_Gradient_Descent_Optimizers/
│   ├── program_01.py  Program_01.ipynb  README.md
│   ├── outputs/                  figures + metrics.csv
│   └── screenshots/
├── Program_02_HuggingFace_CNN/   (same layout + MODEL_CARD.md)
├── Program_03_Residual_CNN_Transfer_Learning/   TensorFlow / Keras
│   ├── README.md  program_03.py
│   ├── notebooks/                Program_3_Residual_CNN_Transfer_Learning.ipynb (Colab-ready)
│   ├── src/                      data_loader, plain_cnn, residual_cnn, transfer_learning, training, evaluation, explainability
│   ├── results/                  graphs/ feature_maps/ gradcam/ comparison/
│   ├── documentation/            Program_3_Report.md, observations.md
│   ├── screenshots/
│   └── outputs/                  model checkpoints (git-ignored)
├── Program_04_MultiKernel_CNN_AGNews/
├── Program_05_RNN_BPTT_MFCC/
└── Program_06_RNN_LSTM_GRU/
```

## Conclusion
The six programs cover the path from optimisation fundamentals (gradient descent variants, adaptive optimizers,
regularization, residual connections) through convolution (by hand, in CNNs, in residual CNNs and with transfer
learning and Grad-CAM) to recurrent networks
(BPTT in NumPy, gated cells, gradient behaviour and sequence classification). Several hypotheses were confirmed by
measurement – residual connections made a 24-layer MLP trainable and a 25-layer CNN more accurate than its plain
counterpart, transfer learning beat training from scratch on a 10,000-image CIFAR-10 subset, gated cells kept gradients orders of magnitude larger
than a SimpleRNN, clipping prevented divergence – while others were not: on AG News a bag-of-embeddings baseline matched
the CNN, L2 regularization did not improve test accuracy in Program 1, and at 13 layers residual connections gave no
advantage in Program 3. All results come from single demo runs and should be read with that limitation in mind.

## License
[MIT](LICENSE)
