# Deep Learning Lab — USN 1BM25AI442

Continuous Evaluation programs for the Deep Learning Lab.

## Programs currently included

### CE: Fashion-MNIST MLP experiments
File: `program-01/fashion_mnist_mlp_experiments.py`

This program demonstrates:
- Batch, stochastic, and mini-batch gradient descent
- SGD, SGD with momentum, Adam, RMSprop, and AdamW
- Constant and scheduled learning rates
- Overfitting analysis
- Dropout, L2 regularization, and data augmentation
- Early stopping
- Plain MLP vs residual MLP

## Setup

Python 3.10+ is recommended.

```bash
pip install -r requirements.txt
python program-01/fashion_mnist_mlp_experiments.py
```

The script downloads Fashion-MNIST through TensorFlow/Keras. Configure the subset sizes, epochs, and batch sizes near the top of the script to suit your computer.

## Experimental notes

- The same fixed train/validation/test split and random seed are used across comparable runs.
- Results are printed and saved to `results.csv`.
- Data augmentation is applied only to training images.
- Test data is reserved for final evaluation.
- Accuracy values depend on the environment and training configuration; do not copy example values as measured results.

## Adding other CE programs

Add each additional lab program in a clearly named file and update this README with its aim, dependencies, and run command.


## Program 2 — NumPy Convolution, Pooling, and CIFAR-10 CNN

Folder: `program-02/`

File: `program-02/program_02_cnn_cifar10.py`

This program introduces the Hugging Face Hub, loads CIFAR-10 using the Hugging Face `datasets` library, inspects a public model card, implements 2-D convolution and max-pooling using NumPy, and trains a basic TensorFlow CNN for CIFAR-10 classification.

Run:

```bash
pip install -r requirements.txt
python program-02/program_02_cnn_cifar10.py
```

By default, a subset of CIFAR-10 is used to reduce runtime. Set `USE_FULL_DATASET = True` in the script to train on the full training split. The script saves `cifar10_cnn.keras` and `training_accuracy.png`.


## Program 3 — Residual CNNs and Transfer Learning
Folder: `program-03/`
Run: `python program-03/program_03_residual_transfer_gradcam.py`
Includes plain/residual CNN comparison, augmentation, batch normalization, frozen/partially fine-tuned MobileNetV2, feature maps, and Grad-CAM.

## Program 4 — Multi-kernel 1D CNN for AG News
Folder: `program-04/`
Run: `python program-04/program_04_agnews_multikernel.py`
Compares mean-pooled embeddings, multi-kernel word CNN, and a word-character feature fusion extension with ablation.

## Program 5 — NumPy RNN and BPTT
Folder: `program-05/`
Run: `python program-05/program_05_numpy_rnn_mfcc.py`
Includes NumPy BPTT, numerical gradient verification, hidden-state visualization, and spoken-digit classification when prepared MFCC data is supplied as `spoken_digits_mfcc.npz` containing `X` and `y`.

## Program 6 — RNN, LSTM, GRU and Sentiment
Folder: `program-06/`
Run: `python program-06/program_06_rnn_lstm_gru.py`
Includes a synthetic memory task, gradient stability demonstration, and masked sentiment models with parameter-count and training-time comparisons.
