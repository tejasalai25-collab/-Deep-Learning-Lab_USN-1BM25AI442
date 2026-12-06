# Deep Learning Lab — Continuous Evaluation

**Repository:** Deep Learning Lab  
**Programs:** 01–06  
**Language:** Python  
**Frameworks:** TensorFlow/Keras, NumPy, Hugging Face Datasets

This repository contains six lab programs. Each program has its own folder with its Python source code and a short guide.

## Repository structure

| Folder | Program |
|---|---|
| `program-01/` | Fashion-MNIST MLP: optimizers, learning rates, regularization and residual MLP |
| `program-02/` | NumPy convolution and pooling; CIFAR-10 CNN |
| `program-03/` | Plain vs residual CNN; augmentation, batch normalization, transfer learning and Grad-CAM |
| `program-04/` | Multi-kernel 1D CNN for AG News |
| `program-05/` | NumPy RNN, backpropagation through time and spoken-digit MFCC pipeline |
| `program-06/` | SimpleRNN, LSTM, GRU, gradient stability and sentiment classification |

## Setup

Use Python 3.10 or 3.11 in a virtual environment. A GPU is recommended for the CNN/transfer-learning experiments, but the scripts use configurable subsets to reduce runtime.

```bash
git clone https://github.com/tejasalai25-collab/-Deep-Learning-Lab_USN-1BM25AI442.git
cd -Deep-Learning-Lab_USN-1BM25AI442
python -m venv .venv
```

Activate the environment:

- Windows PowerShell: `.venv\Scripts\Activate.ps1`
- macOS/Linux: `source .venv/bin/activate`

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run a program

Run one program at a time from the repository root:

```bash
python program-01/fashion_mnist_mlp_experiments.py
python program-02/program_02_cnn_cifar10.py
python program-03/program_03_residual_transfer_gradcam.py
python program-04/program_04_agnews_multikernel.py
python program-05/program_05_numpy_rnn_mfcc.py
python program-06/program_06_rnn_lstm_gru.py
```

The first run may download datasets or pretrained weights, so an internet connection is required for those experiments. Read the README inside each program folder for program-specific details and input requirements.

## Outputs and evidence

- Save generated plots, model files, logs, and measured metrics in the corresponding program folder under an `outputs/` directory.
- Record the actual dataset/subset size, epochs, validation/test metrics, and observations after running each program.
- Add screenshots of successful execution and important plots if your lab submission requires them.
- Do not report placeholder or unexecuted values as experimental results.

**Program 5 input note:** The optional spoken-digit classification stage expects `spoken_digits_mfcc.npz` with arrays `X` (shape N × T × F) and `y` (digit labels 0–9). Without this prepared MFCC file, the NumPy RNN/BPTT and gradient-check demonstrations can still be run, but the spoken-digit classification experiment cannot be completed.

## Reproducibility

Set the random seeds in the scripts before comparing experiments. Results may vary with hardware, TensorFlow version, dataset subset, and training configuration. Use the same settings when comparing models.

## Automated check

GitHub Actions checks Python syntax for all six program files when code is pushed. This check does not train the models or verify numerical accuracy; run the programs and record real outputs separately.

## Academic integrity

This repository contains implementation code and experiment scaffolding. Review the code, understand each experiment, execute it yourself, and be prepared to explain the methodology and results during evaluation.
