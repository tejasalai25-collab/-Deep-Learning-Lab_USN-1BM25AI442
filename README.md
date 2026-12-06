# Deep Learning Lab — USN 1BM25AI442

Continuous Evaluation programs for the Deep Learning Lab.

## Programs currently included

### CE: Fashion-MNIST MLP experiments
File: `fashion_mnist_mlp_experiments.py`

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
python fashion_mnist_mlp_experiments.py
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
