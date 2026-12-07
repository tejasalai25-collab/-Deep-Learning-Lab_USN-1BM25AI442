---
license: mit
tags: [image-classification, cifar10, pytorch, cnn, coursework]
datasets: [uoft-cs/cifar10]
metrics: [accuracy, f1]
---

# Model Card – CIFAR-10 Basic CNN (Program 2, 1BM25AI442)

## Model details
* **Model name:** `cifar10-basic-cnn-1bm25ai434`
* **Developed by:** Tejas Alai (USN 1BM25AI442), BMS College of Engineering – Deep Learning self-learning component.
* **Architecture:** 5 convolution layers (3×3 kernels, 32-32-64-64-128 filters, ReLU) with 3 max-pooling
  layers, followed by Dense(256)–ReLU–Dropout(0.5)–Dense(10)–Softmax. 666,538 trainable parameters.
* **Framework:** PyTorch 2.6.0+cu124. Not uploaded to the Hugging Face Hub (local coursework model).

## Intended use
Educational demonstration of a basic convolutional neural network for 32×32 colour image classification
into the 10 CIFAR-10 classes. **Not intended** for production use or for images outside the CIFAR-10 domain.

## Training data
`uoft-cs/cifar10` from the Hugging Face Hub: 45,000 training images and 5,000 validation
images (stratified split of the official training set). Per-channel normalisation with training statistics,
random ±4 px translation and horizontal-flip augmentation.

## Training procedure
Adam (lr 0.001), cosine decay, batch 128, 25 epochs (run mode `demo`), seed 42;
weights from the best validation epoch (21) retained. Training time 131 s on cuda.

## Evaluation (official CIFAR-10 test set, 10,000 images)
| Metric | Value |
|---|---|
| Accuracy | 0.8386 |
| Macro precision | 0.8388 |
| Macro recall | 0.8386 |
| Macro F1 | 0.8382 |

Weakest classes (per-class recall): cat (0.696), bird (0.722), dog (0.778).

## Limitations
* Low-resolution (32×32) inputs only; confuses visually similar classes (e.g. cat/dog, automobile/truck).
* Small, shallow model without batch normalisation; modern architectures reach considerably higher accuracy.
* CIFAR-10 contains a narrow, Western-centric set of everyday objects; predictions on other image
  distributions are unreliable.
