# Program 2 – Hugging Face, NumPy Convolution, Max Pooling and CNN

**Student:** Tejas Alai · **USN:** 1BM25AI442 · **Branch:** AIML, Third Year B.E. · BMS College of Engineering, Bengaluru
**Subject:** Deep Learning – Self-Learning Component (Continuous Evaluation)

| File | Description |
|---|---|
| [`program_02.py`](program_02.py) | Complete implementation (single source of truth) |
| [`Program_02.ipynb`](Program_02.ipynb) | Executed notebook with all outputs |
| [`MODEL_CARD.md`](MODEL_CARD.md) | Model card of the trained CIFAR-10 CNN (generated from measured metrics) |
| [`outputs/`](outputs) | Figures, [`metrics.csv`](outputs/metrics.csv), [`classification_report.txt`](outputs/classification_report.txt) |
| [`screenshots/`](screenshots) | Screenshots of the executed notebook cells |

## 1. Aim
To introduce the Hugging Face Hub, dataset loading and model cards; to implement 2D convolution and max pooling from
scratch with NumPy and study kernel size, stride and padding; and to build and evaluate a basic CNN for CIFAR-10.

## 2. Objectives
1. Query Hub repositories, load, inspect and preprocess a public dataset with the `datasets` library, and read a model card.
2. Implement convolution (element-wise multiply + sum over sliding windows) and max pooling with NumPy loops only.
3. Compare 3×3 / 5×5 kernels, strides 1–3, valid and same padding, and verify the output-size formula.
4. Train a CNN (Conv–ReLU–MaxPool blocks + Dense + Softmax) on CIFAR-10 and evaluate accuracy, precision, recall,
   F1, confusion matrix and sample predictions; write a model card for it.

## 3. Theory
* **Hugging Face Hub** hosts git-based *model repositories* (weights, config, tokenizer, `README.md` model card),
  *dataset repositories* (data files, usually Parquet, plus a dataset card) and *Spaces* (demo apps). `datasets`
  downloads a repository once, caches it as memory-mapped Apache Arrow tables and exposes `map`/`filter` transforms.
  A **model card** documents a model's architecture, intended use, training data, evaluation and limitations.
* **Convolution (cross-correlation):** Y[i,j] = Σₘ Σₙ X[i·s+m, j·s+n]·K[m,n]. Output size per dimension:
  **o = ⌊(n + 2p − k)/s⌋ + 1**. *Valid* padding: p = 0. *Same* padding: zeros added so that o = ⌈n/s⌉.
* **Max pooling** keeps the largest value of each window: halves the resolution for 2×2/stride 2, has no parameters and
  gives small translation invariance.
* **CNN:** stacked convolutions learn local features (edges → textures → parts), pooling reduces resolution, dense layers
  classify; softmax turns logits into class probabilities.

## 4. Tools and Libraries
Python 3.11, NumPy (Parts B–D, no library convolution/pooling functions), `datasets` 5.x and `huggingface_hub` (Part A),
PyTorch 2.6 (Part E), scikit-learn (metrics), Matplotlib/seaborn. GPU: RTX 3070 Laptop (WSL2).

## 5. Dataset
* **Rotten Tomatoes** (`cornell-movie-review-data/rotten_tomatoes`): 8,530 / 1,066 / 1,066 movie-review sentences,
  balanced positive/negative – used to demonstrate Hub loading and preprocessing.
* **CIFAR-10** (`uoft-cs/cifar10` on the Hub): 60,000 colour images 32×32, 10 classes (airplane, automobile, bird, cat,
  deer, dog, frog, horse, ship, truck). Split: **45,000 train / 5,000 validation** (stratified from the official training
  set) / **10,000 official test**. Per-channel normalisation with training statistics
  (mean 0.4911/0.4818/0.4461, std 0.2470/0.2435/0.2616).

## 6. Algorithm
1. `HfApi.dataset_info` → repository metadata; `load_dataset` → `DatasetDict`; inspect features/labels; `map` adds a
   word-count column; `filter` keeps short reviews; `ModelCard.load` reads a public model card.
2. `conv2d_numpy(x, K, stride, padding)`: pad (if requested) → for every output position take the k×k patch → multiply
   element-wise by K → sum. `maxpool2d_numpy(x, size, stride)`: take the max of every window.
3. Verify both against an independent vectorised NumPy formulation (`sliding_window_view` + `einsum`/`max`).
4. CNN: train with Adam (lr 1e-3), cosine decay, batch 128, random ±4 px shift + horizontal flip augmentation, 25 epochs;
   keep the weights of the best validation epoch; evaluate once on the test set.

## 7. Implementation
* `conv2d_numpy`, `pad2d`, `same_padding`, `maxpool2d_numpy` – explicit Python loops over output positions.
* `CifarCNN` – Conv3×3(32)–ReLU–Conv3×3(32)–ReLU–MaxPool → Conv3×3(64)–ReLU–Conv3×3(64)–ReLU–MaxPool →
  Conv3×3(128)–ReLU–MaxPool → Flatten(2048) → Dense(256)–ReLU–Dropout(0.5) → Dense(10) → Softmax;
  **666,538 trainable parameters**.
* `model_summary` – per-layer output shapes via forward hooks; feature maps captured with hooks.

## 8. Execution Instructions
```powershell
cd Program_02_HuggingFace_CNN
python program_02.py                       # or run Program_02.ipynb
```
Demo mode trains 25 epochs (full mode: 60). **Execution time (demo, RTX 3070):** ≈ 3 min (≈ 5.5 min when CIFAR-10 is
downloaded and decoded for the first time).

## 9. Output
| Figure | Content |
|---|---|
| [huggingface_dataset_inspection.png](outputs/huggingface_dataset_inspection.png) | review lengths and label balance |
| [convolution_output.png](outputs/convolution_output.png) | 3×3 / 5×5 kernels on a synthetic and a CIFAR image |
| [kernel_stride_padding.png](outputs/kernel_stride_padding.png) | 8 kernel × stride × padding combinations |
| [max_pooling_output.png](outputs/max_pooling_output.png) | 2×2/s2, 2×2/s1, 3×3/s2, 4×4/s4 pooling |
| [feature_maps.png](outputs/feature_maps.png) | learned conv1 and conv3 feature maps |
| [cnn_accuracy.png](outputs/cnn_accuracy.png), [cnn_loss.png](outputs/cnn_loss.png) | training curves |
| [confusion_matrix.png](outputs/confusion_matrix.png) | test confusion matrix |
| [sample_predictions.png](outputs/sample_predictions.png) | 16 test images with true / predicted labels |

![Convolution](outputs/convolution_output.png)
![Max pooling](outputs/max_pooling_output.png)
![Accuracy](outputs/cnn_accuracy.png)
![Confusion matrix](outputs/confusion_matrix.png)
![Predictions](outputs/sample_predictions.png)

**Execution screenshots:** [execution](screenshots/program_02_execution.png) · [Hugging Face](screenshots/program_02_huggingface.png) ·
[model card](screenshots/program_02_model_card.png) · [dataset](screenshots/program_02_dataset.png) ·
[convolution](screenshots/program_02_convolution.png) · [max pooling](screenshots/program_02_max_pooling.png) ·
[model summary](screenshots/program_02_model_summary.png) · [training](screenshots/program_02_training.png) ·
[curves](screenshots/program_02_curves.png) · [evaluation](screenshots/program_02_evaluation.png) ·
[predictions](screenshots/program_02_predictions.png) · [final metrics](screenshots/program_02_final_metrics.png)

## 10. Results (demo run, seed 42)

**Step-by-step convolution:** 5×5 input 1…25 with the vertical-edge kernel [[1,0,−1]]×3 gives a 3×3 output of −6
everywhere (each window: left column − right column = 3 × (−2)). Both the NumPy loop implementation and max pooling match
the vectorised NumPy reference exactly.

**Output sizes (64×64 input) – all match o = ⌊(n + 2p − k)/s⌋ + 1**

| Kernel | Stride | Padding | Total pad | Output |
|---|---|---|---|---|
| 3×3 | 1 | valid | 0 | 62×62 |
| 3×3 | 2 | valid | 0 | 31×31 |
| 3×3 | 1 | same | 2 | 64×64 |
| 3×3 | 2 | same | 1 | 32×32 |
| 5×5 | 1 | valid | 0 | 60×60 |
| 5×5 | 3 | valid | 0 | 20×20 |
| 5×5 | 1 | same | 4 | 64×64 |
| 5×5 | 3 | same | 4 | 22×22 |

Max pooling on [[1,3,2,1],[4,6,5,0],[3,1,9,2],[0,2,4,8]]: 2×2/stride 2 → [[6,5],[3,9]]; 2×2/stride 1 → 3×3 output
[[6,6,5],[6,9,9],[3,9,9]].

**CIFAR-10 CNN (10,000 test images)**

| Metric | Value |
|---|---|
| Test accuracy | **0.8386** |
| Macro precision | 0.8388 |
| Macro recall | 0.8386 |
| Macro F1 | 0.8382 |
| Best validation accuracy | 0.8412 (epoch 21 of 25) |
| Training time | 131 s on GPU |
| Trainable parameters | 666,538 |

| Class | Precision | Recall | F1 |
|---|---|---|---|
| airplane | 0.8397 | 0.8640 | 0.8517 |
| automobile | 0.9395 | 0.9310 | 0.9352 |
| bird | 0.8076 | 0.7220 | 0.7624 |
| cat | 0.7117 | 0.6960 | 0.7037 |
| deer | 0.8014 | 0.8230 | 0.8120 |
| dog | 0.7561 | 0.7780 | 0.7669 |
| frog | 0.8335 | 0.9010 | 0.8659 |
| horse | 0.8611 | 0.8620 | 0.8616 |
| ship | 0.9374 | 0.8990 | 0.9178 |
| truck | 0.9001 | 0.9100 | 0.9050 |

## 11. Observations
* The Hub API returned the repository files (three Parquet splits + README dataset card) and metadata; `map`/`filter`
  produced new columns/subsets without modifying the cached data. The DistilBERT model card carried YAML metadata
  (license apache-2.0, datasets, tags) and the standard sections (description, intended uses & limitations, training data,
  training procedure, evaluation).
* Edge kernels (Sobel) respond only at intensity changes in one direction, the Gaussian blurs, and the Laplacian of
  Gaussian highlights outlines. With *same* zero padding on the natural image, a dark/bright frame appears at the
  borders: the kernel sees artificial zeros outside the image.
* Increasing the stride reduces the output size roughly by the stride factor; larger kernels shrink valid outputs more.
* The CNN's training and validation accuracy stayed close (0.840 vs 0.841), so the augmentation + dropout kept
  overfitting low. The hardest classes were cat (recall 0.696), bird (0.722) and dog (0.778); the confusion matrix shows
  cat ↔ dog as the most frequent confusion (132 cats predicted as dog, 122 dogs as cat), followed by automobile → truck
  (48), while automobile, frog, ship and truck reached a recall of about 0.90 or higher.

## 12. Conclusion
The Hugging Face `datasets`/`huggingface_hub` libraries make public datasets and model documentation accessible with a
few lines of code. Implementing convolution and pooling by hand confirmed the output-size formula and showed what
kernels, stride and padding do to a feature map. A compact five-convolution CNN reached 83.9% test accuracy on CIFAR-10
in 25 epochs; the remaining errors are concentrated in visually similar animal classes. A model card documenting the
trained network is in [`MODEL_CARD.md`](MODEL_CARD.md).
