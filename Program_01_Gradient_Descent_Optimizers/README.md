# Program 1 – Gradient Descent, Optimizers, Regularization and Residual MLPs

**Student:** Tejas Alai · **USN:** 1BM25AI442 · **Branch:** AIML, Third Year B.E. · BMS College of Engineering, Bengaluru
**Subject:** Deep Learning – Self-Learning Component (Continuous Evaluation)

| File | Description |
|---|---|
| [`program_01.py`](program_01.py) | Complete implementation (single source of truth, percent-format cells) |
| [`Program_01.ipynb`](Program_01.ipynb) | Executed notebook with all outputs |
| [`outputs/`](outputs) | Figures (PNG) and [`metrics.csv`](outputs/metrics.csv) |
| [`screenshots/`](screenshots) | Screenshots of the executed notebook cells |

## 1. Aim
To demonstrate batch, stochastic and mini-batch gradient descent on a small dataset; to compare momentum-based and
adaptive optimizers with constant and scheduled learning rates using an MLP on a Fashion-MNIST subset; to investigate
overfitting and the effect of dropout, L2 regularization, data augmentation and early stopping; and to compare plain
and residual MLPs under controlled conditions.

## 2. Objectives
1. Implement BGD, SGD and mini-batch GD with manually derived gradients and compare convergence and number of updates.
2. Load, inspect and normalise Fashion-MNIST with properly separated train / validation / test sets.
3. Compare SGD, SGD + Momentum, RMSprop, Adam and AdamW with constant, step, exponential and cosine learning rates.
4. Demonstrate overfitting and compare baseline, dropout, L2, augmentation and combined regularization.
5. Apply early stopping on validation loss and restore the best weights.
6. Compare a plain MLP and a residual MLP with the same number of layers and parameters.

## 3. Theory
* **Gradient descent** updates parameters as θ ← θ − η ∇L(θ). *Batch GD* uses the full dataset per update (exact but
  few updates), *SGD* uses one sample (many cheap, noisy updates), *mini-batch GD* uses *b* samples (the usual
  compromise; uses vectorised hardware efficiently).
* **Momentum** accumulates a velocity v ← βv + g, smoothing noisy gradients and accelerating along consistent
  directions. **RMSprop** divides each parameter's step by a running RMS of its gradients. **Adam** combines both with bias
  correction. **AdamW** applies weight decay directly to the weights (decoupled), instead of through the gradient.
* **Learning-rate schedules** take large steps early and small steps late: step decay (×γ every k epochs),
  exponential decay (×γ every epoch) and cosine decay (η·½(1+cos(πt/T))).
* **Overfitting** occurs when a high-capacity model memorises a small training set: training loss keeps falling while
  validation loss rises. **Dropout** randomly zeroes activations during training; **L2** adds λ/2·ΣW² to the loss;
  **data augmentation** creates new label-preserving training views; **early stopping** stops when validation loss stops
  improving and restores the best weights.
* **Residual connections** compute h ← ReLU(h + F(h)). The identity path lets the signal and the gradient pass through
  many layers unchanged, which makes deep networks trainable.

## 4. Tools and Libraries
Python 3.11, NumPy (Part A – manual gradients), PyTorch 2.6 + torchvision (Fashion-MNIST, MLPs), pandas, Matplotlib,
seaborn. Executed on an NVIDIA RTX 3070 Laptop GPU (CUDA 12.4) under WSL2 Ubuntu 24.04; CPU fallback is automatic.

## 5. Dataset
* **Part A:** synthetic linear-regression data, n = 500, 2 features, y = 3x₁ − 2x₂ + 1 + N(0, 0.5²), seed 42.
* **Parts B–F:** [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) – 70,000 grayscale 28×28 images of 10
  clothing classes (T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot).
  Demo configuration: **12,000 training** and **3,000 validation** images (stratified subsets of the official
  training split) and the full **10,000-image official test split**. Pixels scaled to [0,1], then standardised with the
  training-subset mean (0.2868) and std (0.3537). Each class has exactly 1,200 training images. The overfitting study (Part D/E) uses a stratified **2,000-image**
  subset of the training subset.

## 6. Algorithm
1. Part A: initialise w = 0, b = 0; for each epoch shuffle the data; for each batch compute ŷ = Xw + b and the analytical
   gradients ∂L/∂w = (2/n)Xᵀ(ŷ − y), ∂L/∂b = (2/n)Σ(ŷ − y); update w, b; record loss after every update and epoch.
2. Load Fashion-MNIST, build stratified subsets, standardise with training statistics.
3. For every optimizer × schedule: reset the seed (identical initial weights), train the MLP 784-256-128-10 for 15
   epochs, evaluate on validation after each epoch and on test at the end.
4. Train the large MLP 784-512-512-10 on 2,000 images for 60 epochs with each regularization variant.
5. Repeat baseline and combined training with early stopping (patience 5 on validation loss), restore best weights.
6. Train plain and residual MLPs (depth 8 and 24, width 128) with SGD + Momentum for 20 epochs and compare.
7. Save every result with its configuration to `outputs/metrics.csv`.

## 7. Implementation
* `gradient_descent()` – one generic NumPy loop; batch size n → BGD, 1 → SGD, 32 → mini-batch GD.
* `train()` – shared PyTorch loop (data on GPU, mini-batches of 128, cross-entropy, optional explicit L2, optional
  vectorised augmentation via `affine_grid`/`grid_sample`, optional scheduler and early stopping with best-weight restore).
* `MLP`, `PlainMLP`, `ResidualMLP` – the residual MLP groups the same Linear layers into blocks
  `h = ReLU(h + W₂·ReLU(W₁h))`, so both networks have identical parameter counts.

## 8. Execution Instructions
```powershell
cd Program_01_Gradient_Descent_Optimizers
python program_01.py                       # or open Program_01.ipynb and Run All
```
`DL_RUN_MODE=smoke|demo|full` selects the configuration (see [../docs/execution_guide.md](../docs/execution_guide.md)).
**Execution time (demo, RTX 3070):** about 2 minutes for the whole notebook.

| Mode | Train / val / test | Optimizer epochs | Overfit set / epochs | Residual epochs / depths |
|---|---|---|---|---|
| smoke | 2,000 / 500 / 1,000 | 2 | 500 / 4 | 2 / [8] |
| **demo (reported)** | **12,000 / 3,000 / 10,000** | **15** | **2,000 / 60** | **20 / [8, 24]** |
| full | 54,000 / 6,000 / 10,000 | 30 | 5,000 / 100 | 40 / [8, 24, 48] |

## 9. Output
| Figure | Content |
|---|---|
| [gradient_descent_comparison.png](outputs/gradient_descent_comparison.png) | loss vs epochs, loss vs updates, parameter trajectories |
| [fashion_mnist_samples.png](outputs/fashion_mnist_samples.png) | sample images with labels |
| [optimizer_comparison.png](outputs/optimizer_comparison.png) | validation-accuracy heatmap and grouped bars |
| [training_loss.png](outputs/training_loss.png), [validation_loss.png](outputs/validation_loss.png) | loss curves per optimizer / per schedule |
| [optimizer_accuracy_and_schedules.png](outputs/optimizer_accuracy_and_schedules.png) | accuracy curves and the four LR schedules |
| [overfitting_demo.png](outputs/overfitting_demo.png) | baseline train vs validation curves |
| [regularization_comparison.png](outputs/regularization_comparison.png) | dropout / L2 / augmentation / combined |
| [early_stopping.png](outputs/early_stopping.png) | best epoch and restored weights |
| [residual_mlp_comparison.png](outputs/residual_mlp_comparison.png) | plain vs residual MLP |

![Gradient descent](outputs/gradient_descent_comparison.png)
![Optimizers](outputs/optimizer_comparison.png)
![Regularization](outputs/regularization_comparison.png)
![Residual](outputs/residual_mlp_comparison.png)

**Execution screenshots** (rendered from the executed notebook): [execution](screenshots/program_01_execution.png) ·
[dataset](screenshots/program_01_dataset.png) · [gradient descent](screenshots/program_01_gradient_descent.png) ·
[optimizer results](screenshots/program_01_optimizer_results.png) · [regularization](screenshots/program_01_regularization.png) ·
[early stopping](screenshots/program_01_early_stopping.png) · [residual](screenshots/program_01_residual.png) ·
[final metrics](screenshots/program_01_final_metrics.png)

## 10. Results (demo run, seed 42)

**A. Gradient descent (50 epochs; least-squares optimum MSE ≈ 0.2579)**

| Method | Batch size | LR | Parameter updates | Final MSE |
|---|---|---|---|---|
| Batch GD | 500 | 0.10 | 50 | 0.2579 |
| Stochastic GD | 1 | 0.01 | 25,000 | 0.2611 |
| Mini-batch GD | 32 | 0.05 | 800 | 0.2582 |

**C. Final validation accuracy after 15 epochs (MLP 784-256-128-10)**

| Optimizer | Constant | Step decay | Exponential decay | Cosine decay |
|---|---|---|---|---|
| SGD (lr 0.1) | 0.8363 | 0.8633 | 0.8607 | 0.8627 |
| SGD + Momentum (lr 0.01, β 0.9) | **0.8647** | 0.8617 | 0.8603 | 0.8630 |
| RMSprop (lr 1e-3) | 0.8543 | 0.8713 | 0.8677 | 0.8723 |
| Adam (lr 1e-3) | 0.8623 | 0.8697 | 0.8723 | 0.8733 |
| AdamW (lr 1e-3, wd 0.01) | 0.8593 | 0.8720 | 0.8707 | **0.8740** |

Test accuracy of the same 20 models ranges from 0.8293 (SGD, constant) to 0.8701 (RMSprop, cosine); the configuration
selected by validation accuracy, **AdamW + cosine decay**, scored 0.8665 on the test set. See `metrics.csv`.

**D. Regularization (2,000 training images, MLP 784-512-512-10, Adam, 60 epochs)**

| Variant | Train acc | Val acc | Gap | Final val loss | Min val loss | Test acc |
|---|---|---|---|---|---|---|
| Baseline | 0.9995 | 0.8273 | 0.1722 | 1.1358 | 0.5024 | 0.8149 |
| Dropout 0.4 | 0.9835 | 0.8273 | 0.1562 | 0.8390 | 0.4833 | **0.8172** |
| L2 λ = 1e-3 | 0.9945 | 0.8073 | 0.1872 | 0.8346 | 0.5086 | 0.7999 |
| Data augmentation | 0.9035 | 0.8230 | 0.0805 | 0.5606 | 0.5124 | 0.8163 |
| Combined | 0.8330 | 0.8033 | 0.0297 | 0.5386 | 0.4930 | 0.7945 |

**E. Early stopping (patience 5, monitor = validation loss)**

| Model | Stopped after | Best epoch | Best val loss | Train acc | Val acc | Test acc |
|---|---|---|---|---|---|---|
| Baseline + ES | 9 epochs | 4 | 0.5024 | 0.8775 | 0.8130 | 0.8026 |
| Combined + ES | 24 epochs | 19 | 0.5386 | 0.8170 | 0.8003 | 0.7974 |

**F. Plain vs residual MLP (width 128, SGD + Momentum lr 0.01, 20 epochs)**

| Model | Parameters | Final train loss | Val acc | Test acc | Epochs to 80% val acc | Train time |
|---|---|---|---|---|---|---|
| Plain, depth 8 | 233,866 | 0.6048 | 0.7613 | 0.7489 | never | 6.0 s |
| Residual, depth 8 | 233,866 | 0.1561 | 0.8573 | 0.8502 | 1 | 5.9 s |
| Plain, depth 24 | 498,058 | 2.3026 | 0.1000 | 0.1000 | never | 11.4 s |
| Residual, depth 24 | 498,058 | 0.1278 | 0.8537 | **0.8554** | 1 | 15.8 s |

## 11. Observations
* All three GD variants reach the least-squares optimum. SGD needs 500× more updates than batch GD and stays slightly
  above the optimum because of gradient noise with a constant LR; mini-batch GD gets there with 800 cheap updates.
* With a constant LR, plain SGD is clearly the weakest optimizer (0.836). Every LR schedule improved SGD (+2.4 to 2.7
  points), RMSprop, Adam and AdamW; for SGD + Momentum the constant LR was marginally best (differences ≤ 0.5 points).
  Differences between the best configurations (≈0.87) are within about one point and come from a single seed.
* The baseline in Part D overfits clearly: the validation loss is lowest at epoch 4 (0.502) and then more than doubles
  (1.136) while training accuracy reaches 99.95%.
* Augmentation gave the largest gap reduction (0.17 → 0.08) with almost unchanged test accuracy; dropout reduced the gap
  slightly and gave the best test accuracy; L2 (λ = 1e-3) lowered the final validation loss but did not improve the
  accuracy gap or test accuracy here. The combined model almost removed the gap but under-fitted in 60 epochs.
* Early stopping recovered the best-epoch weights (epoch 4 for the baseline) and avoided 51 wasted epochs; with this tiny
  training set its test accuracy (0.803) is slightly below the dropout model trained for 60 epochs.
* The 24-layer plain MLP did not learn at all (loss stuck at ln 10 = 2.3026, chance accuracy), while the residual MLP with
  the same layers and parameters reached 85.5% test accuracy and passed 80% validation accuracy after the first epoch.

## 12. Conclusion
Mini-batch gradient descent combined with momentum or an adaptive optimizer and a decaying learning rate gave the best
training results on this MLP. Overfitting on a small training set was clearly visible and was reduced most effectively
by data augmentation and dropout; early stopping provides a cheap safeguard by restoring the best-validation weights.
Residual connections were the decisive factor for depth: with identical capacity, the residual MLP trained reliably
while the deep plain MLP failed. All conclusions apply to this dataset subset, architecture and epoch budget.
