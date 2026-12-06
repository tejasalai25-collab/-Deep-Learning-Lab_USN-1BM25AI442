# Program 02 — NumPy Convolution, Pooling and CIFAR-10 CNN

**Aim:** Understand convolution and pooling operations and train a CNN for image classification.

**Run from the repository root:**
```bash
python program-02/program_02_cnn_cifar10.py
```

The program introduces Hugging Face datasets/model-card access, loads a CIFAR-10 subset, implements 2-D convolution and max-pooling using NumPy, and trains a TensorFlow CNN.

An internet connection is required for dataset/model-card downloads. The default subset is intended to reduce runtime; inspect the configuration near the top of the script before increasing it. The script saves a Keras model and a training-accuracy plot. Record the measured test metrics from your own run.
