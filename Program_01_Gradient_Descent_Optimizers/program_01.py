# %% [markdown]
# # Program 1 – Gradient Descent, Optimizers, Regularization and Residual MLPs
#
# **Student:** Tejas Alai  |  **USN:** 1BM25AI442  |  **Branch:** AIML, Third Year B.E.
# **College:** BMS College of Engineering, Bengaluru  |  **Subject:** Deep Learning – Self-Learning Component (CE)
#
# **Objective.** Demonstrate batch, stochastic and mini-batch gradient descent on a small dataset.
# Using an MLP on a subset of Fashion-MNIST, compare momentum-based and adaptive optimizers with
# constant and scheduled learning rates. Investigate overfitting, evaluate dropout, L2
# regularization and data augmentation, apply early stopping, and compare plain and residual
# MLPs under controlled training conditions.
#
# The same file is both the standalone script (`python program_01.py`) and the source of
# `Program_01.ipynb`. The run mode is selected with the environment variable `DL_RUN_MODE`
# (`smoke`, `demo` (default) or `full`); the configuration used is printed and saved with the results.

# %% tags=["shot:program_01_execution"]
import copy
import os
import sys
import time

try:
    HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:  # running inside Jupyter
    HERE = os.getcwd()
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from shared.environment_utils import (data_dir, get_device, get_run_mode, print_environment,
                                      set_seed)
from shared.evaluation_utils import count_parameters, save_metrics
from shared.visualization_utils import (PALETTE, SEQ_CMAP, bar_compare, color, plot_curves,
                                        save_fig, set_style)

set_style()
SEED = 42
MODE = get_run_mode()
OUT = os.path.join(HERE, "outputs")
os.makedirs(OUT, exist_ok=True)
set_seed(SEED)
print_environment()
DEVICE = get_device()

CONFIGS = {
    #            train  val   test   opt_epochs  overfit_n  overfit_epochs  res_epochs  depths
    "smoke": dict(train=2000, val=500, test=1000, opt_epochs=2, overfit_n=500, overfit_epochs=4,
                  res_epochs=2, depths=[8]),
    "demo": dict(train=12000, val=3000, test=10000, opt_epochs=15, overfit_n=2000, overfit_epochs=60,
                 res_epochs=20, depths=[8, 24]),
    "full": dict(train=54000, val=6000, test=10000, opt_epochs=30, overfit_n=5000, overfit_epochs=100,
                 res_epochs=40, depths=[8, 24, 48]),
}
CFG = CONFIGS[MODE]
BATCH = 128
print("Configuration:", CFG, "| batch size:", BATCH, "| seed:", SEED)
METRICS = []  # every experiment appends one row here -> outputs/metrics.csv

# %% [markdown]
# ## Part A – Batch, Stochastic and Mini-Batch Gradient Descent (NumPy, manual gradients)
#
# We fit a linear regression model $\hat y = \mathbf{w}^\top\mathbf{x} + b$ to a small synthetic
# dataset ($n=500$, two features, true parameters $w=[3,-2]$, $b=1$, Gaussian noise $\sigma=0.5$)
# by minimising the mean-squared error $L=\frac1n\sum_i(\hat y_i-y_i)^2$.
# The gradients are derived by hand:
#
# $$\frac{\partial L}{\partial \mathbf w}=\frac{2}{n}X^\top(\hat{\mathbf y}-\mathbf y),\qquad
#   \frac{\partial L}{\partial b}=\frac{2}{n}\sum_i(\hat y_i-y_i)$$
#
# * **Batch GD** – one update per epoch using the gradient of the *whole* dataset (smooth, few updates).
# * **Stochastic GD** – one update per *sample* (n updates per epoch, noisy but fast progress).
# * **Mini-batch GD** – one update per batch of 32 samples (a compromise; standard in deep learning).

# %%
def make_regression(n=500, noise=0.5, seed=SEED):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 2))
    w_true, b_true = np.array([3.0, -2.0]), 1.0
    y = X @ w_true + b_true + noise * rng.normal(size=n)
    return X, y, w_true, b_true


def mse_and_grads(X, y, w, b):
    """Return MSE loss and its analytical gradients w.r.t. w and b."""
    err = X @ w + b - y
    loss = np.mean(err ** 2)
    dw = 2.0 / len(y) * X.T @ err
    db = 2.0 * np.mean(err)
    return loss, dw, db


def gradient_descent(X, y, batch_size, lr, epochs, seed=SEED):
    """Generic GD loop: batch_size = n -> Batch GD, 1 -> SGD, otherwise mini-batch GD."""
    rng = np.random.default_rng(seed)
    n = len(y)
    w, b = np.zeros(X.shape[1]), 0.0
    epoch_loss, update_loss, path = [], [], [(w.copy(), b)]
    updates = 0
    t0 = time.perf_counter()
    for _ in range(epochs):
        idx = rng.permutation(n)
        for start in range(0, n, batch_size):
            batch = idx[start:start + batch_size]
            _, dw, db = mse_and_grads(X[batch], y[batch], w, b)
            w -= lr * dw          # parameter update rule: theta <- theta - lr * grad
            b -= lr * db
            updates += 1
            update_loss.append(mse_and_grads(X, y, w, b)[0])
            path.append((w.copy(), b))
        epoch_loss.append(mse_and_grads(X, y, w, b)[0])
    return dict(w=w, b=b, epoch_loss=np.array(epoch_loss), update_loss=np.array(update_loss),
                updates=updates, time=time.perf_counter() - t0, path=np.array([p[0] for p in path]))


Xr, yr, w_true, b_true = make_regression()
GD_EPOCHS = 50 if MODE != "smoke" else 5
gd_settings = {"Batch GD": dict(batch_size=len(yr), lr=0.1),
               "Stochastic GD": dict(batch_size=1, lr=0.01),
               "Mini-batch GD (32)": dict(batch_size=32, lr=0.05)}
gd_results = {name: gradient_descent(Xr, yr, epochs=GD_EPOCHS, **s) for name, s in gd_settings.items()}

theta_ls = np.linalg.lstsq(np.c_[Xr, np.ones(len(yr))], yr, rcond=None)[0]  # closed-form optimum
noise_floor = mse_and_grads(Xr, yr, theta_ls[:2], theta_ls[2])[0]
rows = []
for name, r in gd_results.items():
    within = np.where(r["epoch_loss"] <= 1.05 * noise_floor)[0]
    rows.append({"method": name, "batch_size": gd_settings[name]["batch_size"], "lr": gd_settings[name]["lr"],
                 "epochs": GD_EPOCHS, "total_updates": r["updates"], "final_mse": r["epoch_loss"][-1],
                 "epochs_to_within_5pct_of_optimum": int(within[0]) + 1 if len(within) else None,
                 "w_learned": np.round(r["w"], 3).tolist(), "b_learned": round(float(r["b"]), 3),
                 "time_s": r["time"]})
    METRICS.append({"section": "A_gradient_descent", "experiment": name, "batch_size": rows[-1]["batch_size"],
                    "lr": rows[-1]["lr"], "epochs": GD_EPOCHS, "updates": r["updates"],
                    "final_train_loss": r["epoch_loss"][-1], "train_time_s": r["time"], "seed": SEED})
gd_table = pd.DataFrame(rows)
print(f"Least-squares optimum MSE (noise floor): {noise_floor:.4f}; true w={w_true}, b={b_true}")
print(gd_table.to_string(index=False))

# %% tags=["shot:program_01_gradient_descent"]
fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
plot_curves(axes[0], {k: v["epoch_loss"] for k, v in gd_results.items()}, "Epoch", "Training MSE (log scale)",
            "Loss vs epochs", logy=True)
for i, (k, v) in enumerate(gd_results.items()):
    axes[1].plot(np.arange(1, v["updates"] + 1), v["update_loss"], label=k, color=color(i), alpha=0.9,
                 linewidth=1.4)
axes[1].set_xscale("log"); axes[1].set_yscale("log")
axes[1].set_xlabel("Number of parameter updates (log scale)"); axes[1].set_ylabel("Training MSE (log scale)")
axes[1].set_title("Loss vs number of updates"); axes[1].legend()
# Parameter trajectories on the loss surface
g1, g2 = np.meshgrid(np.linspace(-0.5, 4, 120), np.linspace(-3, 0.5, 120))
Z = np.array([[mse_and_grads(Xr, yr, np.array([a, c]), b_true)[0] for a, c in zip(r1, r2)] for r1, r2 in zip(g1, g2)])
axes[2].contour(g1, g2, Z, levels=np.logspace(-0.5, 1.3, 14), colors="#c2c2c2", linewidths=0.8)
for i, (k, v) in enumerate(gd_results.items()):
    p = v["path"][: min(len(v["path"]), 400)]
    axes[2].plot(p[:, 0], p[:, 1], color=color(i), label=k, linewidth=1.5, marker="o" if i == 0 else None,
                 markersize=3)
axes[2].plot(*w_true, marker="*", color="#191919", markersize=13, linestyle="none", label="True w")
axes[2].set_xlabel("w1"); axes[2].set_ylabel("w2"); axes[2].set_title("Parameter trajectory (first 400 updates)")
axes[2].legend(loc="lower right"); axes[2].grid(False)
fig.suptitle("Program 1A – Batch vs Stochastic vs Mini-batch Gradient Descent (linear regression)")
fig.tight_layout()
save_fig(fig, os.path.join(OUT, "gradient_descent_comparison.png"))

# %% [markdown]
# **Observation (Part A).** Batch GD makes exactly one update per epoch and its loss decreases
# smoothly but slowly per epoch. SGD performs *n* updates per epoch, so it reaches the region
# of the optimum within the first epoch, but its trajectory is noisy and the final loss
# fluctuates around the optimum (constant learning rate). Mini-batch GD combines the two:
# fewer, less noisy updates than SGD and much faster progress per epoch than Batch GD.
#
# ## Part B – Fashion-MNIST dataset
# Fashion-MNIST contains 70,000 grayscale 28×28 images of 10 clothing categories (60k train / 10k test).
# We take a stratified **training** and **validation** subset from the official training split and keep
# the official **test** split completely separate (it is used only for final reporting, never for tuning).
# Pixels are scaled to [0, 1] and then standardised with the *training-subset* mean and standard deviation.

# %% tags=["shot:program_01_dataset"]
from torchvision.datasets import FashionMNIST

CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag",
           "Ankle boot"]
fm_train = FashionMNIST(os.path.join(data_dir(), "fashion_mnist"), train=True, download=True)
fm_test = FashionMNIST(os.path.join(data_dir(), "fashion_mnist"), train=False, download=True)
X_all = fm_train.data.numpy().astype(np.float32) / 255.0
y_all = fm_train.targets.numpy()
X_test_full = fm_test.data.numpy().astype(np.float32) / 255.0
y_test_full = fm_test.targets.numpy()
print("Official train:", X_all.shape, "official test:", X_test_full.shape, "pixel range:", X_all.min(), X_all.max())

rng = np.random.default_rng(SEED)
train_idx, val_idx = [], []
for c in range(10):  # stratified subset
    idx = rng.permutation(np.where(y_all == c)[0])
    train_idx += list(idx[: CFG["train"] // 10])
    val_idx += list(idx[CFG["train"] // 10: CFG["train"] // 10 + CFG["val"] // 10])
test_idx = rng.permutation(len(y_test_full))[: CFG["test"]]
Xtr, ytr = X_all[train_idx], y_all[train_idx]
Xva, yva = X_all[val_idx], y_all[val_idx]
Xte, yte = X_test_full[test_idx], y_test_full[test_idx]
MEAN, STD = Xtr.mean(), Xtr.std()  # statistics from the training subset only (no leakage)
print(f"Train subset {Xtr.shape}, validation {Xva.shape}, test {Xte.shape}; train mean={MEAN:.4f} std={STD:.4f}")
print("Class counts (train):", np.bincount(ytr).tolist())


def to_tensor(X, y):
    return (torch.tensor((X - MEAN) / STD, dtype=torch.float32, device=DEVICE).unsqueeze(1),
            torch.tensor(y, dtype=torch.long, device=DEVICE))


DATA = {"train": to_tensor(Xtr, ytr), "val": to_tensor(Xva, yva), "test": to_tensor(Xte, yte)}

fig, axes = plt.subplots(2, 10, figsize=(15, 3.6))
for c in range(10):
    for r in range(2):
        img = Xtr[np.where(ytr == c)[0][r]]
        axes[r, c].imshow(img, cmap="gray_r"); axes[r, c].axis("off")
        if r == 0:
            axes[r, c].set_title(f"{c}: {CLASSES[c]}", fontsize=9)
fig.suptitle("Fashion-MNIST samples with class labels (training subset)")
fig.tight_layout()
save_fig(fig, os.path.join(OUT, "fashion_mnist_samples.png"))

# %% [markdown]
# ### Shared training utilities
# All Fashion-MNIST experiments use the same training loop: data held on the GPU (CPU fallback),
# shuffled mini-batches of 128, cross-entropy loss, per-epoch evaluation on the validation set,
# optional explicit L2 penalty $\frac{\lambda}{2}\sum W^2$ (weights only), optional on-the-fly data
# augmentation (random translation of ±2 pixels and horizontal flip), optional learning-rate
# scheduler (stepped once per epoch) and optional early stopping on validation loss.

# %%
class MLP(nn.Module):
    def __init__(self, hidden=(256, 128), dropout=0.0, n_classes=10):
        super().__init__()
        layers, d = [nn.Flatten()], 28 * 28
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            d = h
        layers.append(nn.Linear(d, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def augment_batch(x):
    """Random translation (up to ±2 px) and random horizontal flip, fully vectorised."""
    n = x.shape[0]
    theta = torch.zeros(n, 2, 3, device=x.device)
    flip = torch.where(torch.rand(n, device=x.device) < 0.5, -1.0, 1.0)
    theta[:, 0, 0] = flip
    theta[:, 1, 1] = 1.0
    theta[:, :, 2] = (torch.randint(-2, 3, (n, 2), device=x.device).float() * 2 / 28)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, padding_mode="border", align_corners=False)


@torch.no_grad()
def evaluate(model, X, y, batch=2048):
    model.eval()
    loss, correct = 0.0, 0
    for i in range(0, len(y), batch):
        out = model(X[i:i + batch])
        loss += F.cross_entropy(out, y[i:i + batch], reduction="sum").item()
        correct += (out.argmax(1) == y[i:i + batch]).sum().item()
    return loss / len(y), correct / len(y)


def l2_penalty(model):
    return sum((p ** 2).sum() for n, p in model.named_parameters() if p.dim() > 1)


def train(model, optimizer, epochs, train_data, scheduler=None, l2=0.0, augment=False, patience=None,
          batch_size=BATCH, seed=SEED, verbose=False):
    """Train a model and return the per-epoch history. With `patience`, applies early stopping on
    validation loss and restores the best weights."""
    torch.manual_seed(seed)
    Xt, yt = train_data
    Xv, yv = DATA["val"]
    hist = {k: [] for k in ["train_loss", "train_acc", "val_loss", "val_acc", "lr"]}
    best = (float("inf"), None, 0)
    waited, t0 = 0, time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(yt), device=yt.device)
        for i in range(0, len(yt), batch_size):
            b = perm[i:i + batch_size]
            xb = augment_batch(Xt[b]) if augment else Xt[b]
            loss = F.cross_entropy(model(xb), yt[b])
            if l2 > 0:
                loss = loss + 0.5 * l2 * l2_penalty(model)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        hist["lr"].append(optimizer.param_groups[0]["lr"])
        if scheduler is not None:
            scheduler.step()
        tl, ta = evaluate(model, Xt, yt)
        vl, va = evaluate(model, Xv, yv)
        for k, v in zip(["train_loss", "train_acc", "val_loss", "val_acc"], [tl, ta, vl, va]):
            hist[k].append(v)
        if verbose:
            print(f"  epoch {ep:3d}  train_loss={tl:.4f} train_acc={ta:.4f}  val_loss={vl:.4f} val_acc={va:.4f}")
        if patience is not None:
            if vl < best[0] - 1e-4:
                best, waited = (vl, copy.deepcopy(model.state_dict()), ep), 0
            else:
                waited += 1
                if waited >= patience:
                    print(f"  early stopping at epoch {ep} (best epoch {best[2]}, best val_loss {best[0]:.4f})")
                    break
    if patience is not None and best[1] is not None:
        model.load_state_dict(best[1])  # restore best weights
        hist["best_epoch"], hist["best_val_loss"] = best[2], best[0]
    hist["time"] = time.perf_counter() - t0
    return hist

# %% [markdown]
# ## Part C – Optimizer comparison with constant and scheduled learning rates
#
# Five optimizers × four learning-rate schedules = 20 runs of the *same* MLP (784-256-128-10, ReLU),
# same data, same seed (identical initial weights), batch 128, same epoch budget.
#
# | Optimizer | Update rule (intuition) | Base LR |
# |---|---|---|
# | SGD | $\theta \leftarrow \theta-\eta g$ | 0.1 |
# | SGD + Momentum (0.9) | velocity $v\leftarrow 0.9v+g$, $\theta\leftarrow\theta-\eta v$ (effective step ≈ 10η) | 0.01 |
# | RMSprop | divides by running RMS of gradients (per-parameter adaptive step) | 0.001 |
# | Adam | momentum + RMS scaling with bias correction | 0.001 |
# | AdamW | Adam with *decoupled* weight decay (0.01) | 0.001 |
#
# The base LR of SGD+Momentum is 10× smaller than plain SGD so both have the same *effective*
# step size. Schedules (stepped every epoch): **constant**, **step decay** (×0.5 every
# ⌈E/3⌉ epochs), **exponential decay** (×0.85 per epoch), **cosine decay** to 0 over E epochs.

# %%
OPTIMIZERS = {
    "SGD": lambda p: torch.optim.SGD(p, lr=0.1),
    "SGD+Momentum": lambda p: torch.optim.SGD(p, lr=0.01, momentum=0.9),
    "RMSprop": lambda p: torch.optim.RMSprop(p, lr=1e-3),
    "Adam": lambda p: torch.optim.Adam(p, lr=1e-3),
    "AdamW": lambda p: torch.optim.AdamW(p, lr=1e-3, weight_decay=0.01),
}
E = CFG["opt_epochs"]
SCHEDULES = {
    "Constant": lambda o: None,
    "Step decay": lambda o: torch.optim.lr_scheduler.StepLR(o, step_size=max(1, int(np.ceil(E / 3))), gamma=0.5),
    "Exponential decay": lambda o: torch.optim.lr_scheduler.ExponentialLR(o, gamma=0.85),
    "Cosine decay": lambda o: torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=E),
}
opt_hist = {}
for oname, make_opt in OPTIMIZERS.items():
    for sname, make_sched in SCHEDULES.items():
        set_seed(SEED)
        model = MLP().to(DEVICE)
        opt = make_opt(model.parameters())
        h = train(model, opt, E, DATA["train"], scheduler=make_sched(opt))
        te_loss, te_acc = evaluate(model, *DATA["test"])
        opt_hist[(oname, sname)] = h
        METRICS.append({"section": "C_optimizers", "experiment": f"{oname} | {sname}", "optimizer": oname,
                        "schedule": sname, "lr": h["lr"][0], "epochs": E, "batch_size": BATCH,
                        "train_size": len(ytr), "params": count_parameters(model),
                        "final_train_loss": h["train_loss"][-1], "final_train_acc": h["train_acc"][-1],
                        "final_val_loss": h["val_loss"][-1], "final_val_acc": h["val_acc"][-1],
                        "best_val_acc": max(h["val_acc"]), "test_loss": te_loss, "test_acc": te_acc,
                        "train_time_s": h["time"], "seed": SEED})
        print(f"{oname:13s} {sname:18s} train_acc={h['train_acc'][-1]:.4f} val_acc={h['val_acc'][-1]:.4f} "
              f"test_acc={te_acc:.4f} time={h['time']:.1f}s")

# %% tags=["shot:program_01_optimizer_results"]
opt_df = pd.DataFrame([m for m in METRICS if m["section"] == "C_optimizers"])
pivot = opt_df.pivot(index="optimizer", columns="schedule", values="final_val_acc").loc[
    list(OPTIMIZERS), list(SCHEDULES)]
print("Final validation accuracy (optimizer x schedule):")
print(pivot.round(4).to_string())

fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), gridspec_kw={"width_ratios": [1.15, 1]})
im = axes[0].imshow(pivot.values, cmap=SEQ_CMAP, vmin=pivot.values.min() - 0.01, vmax=pivot.values.max())
axes[0].set_xticks(range(len(SCHEDULES)), list(SCHEDULES)); axes[0].set_yticks(range(len(OPTIMIZERS)), list(OPTIMIZERS))
for i in range(pivot.shape[0]):
    for j in range(pivot.shape[1]):
        v = pivot.values[i, j]
        axes[0].text(j, i, f"{v:.4f}", ha="center", va="center",
                     color="white" if v > pivot.values.mean() else "#191919", fontsize=10)
axes[0].set_title("Final validation accuracy"); axes[0].grid(False)
axes[0].set_xlabel("Learning-rate schedule"); axes[0].set_ylabel("Optimizer")
fig.colorbar(im, ax=axes[0], fraction=0.04, label="Validation accuracy")
w = 0.2
for j, s in enumerate(SCHEDULES):
    vals = pivot[s].values
    axes[1].bar(np.arange(len(OPTIMIZERS)) + (j - 1.5) * w, vals, width=w, label=s, color=color(j),
                edgecolor="white", linewidth=1)
axes[1].set_xticks(range(len(OPTIMIZERS)), list(OPTIMIZERS))
axes[1].set_ylim(pivot.values.min() - 0.03, pivot.values.max() + 0.01)
axes[1].set_ylabel("Validation accuracy"); axes[1].set_xlabel("Optimizer")
axes[1].set_title("Validation accuracy by optimizer and schedule"); axes[1].legend(ncol=2, loc="lower right")
axes[1].grid(axis="x", visible=False)
fig.suptitle(f"Program 1C – Optimizer comparison (MLP, Fashion-MNIST subset, {E} epochs)")
fig.tight_layout()
save_fig(fig, os.path.join(OUT, "optimizer_comparison.png"))

for metric, fname, title in [("train_loss", "training_loss.png", "Training loss"),
                             ("val_loss", "validation_loss.png", "Validation loss")]:
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), sharey=True)
    plot_curves(axes[0], {o: opt_hist[(o, "Constant")][metric] for o in OPTIMIZERS}, "Epoch",
                f"{title} (cross-entropy)", f"{title}: optimizers with constant learning rate")
    plot_curves(axes[1], {s: opt_hist[("Adam", s)][metric] for s in SCHEDULES}, "Epoch",
                f"{title} (cross-entropy)", f"{title}: Adam with different LR schedules")
    fig.suptitle(f"Program 1C – {title} curves")
    fig.tight_layout()
    save_fig(fig, os.path.join(OUT, fname))

fig, axes = plt.subplots(1, 3, figsize=(17, 4.4))
plot_curves(axes[0], {o: opt_hist[(o, "Constant")]["train_acc"] for o in OPTIMIZERS}, "Epoch", "Training accuracy",
            "Training accuracy (constant LR)")
plot_curves(axes[1], {o: opt_hist[(o, "Constant")]["val_acc"] for o in OPTIMIZERS}, "Epoch", "Validation accuracy",
            "Validation accuracy (constant LR)")
plot_curves(axes[2], {s: np.array(opt_hist[("SGD", s)]["lr"]) for s in SCHEDULES}, "Epoch", "Learning rate",
            "Learning-rate schedules (SGD, base LR 0.1)")
fig.suptitle("Program 1C – Accuracy curves and learning-rate schedules")
fig.tight_layout()
save_fig(fig, os.path.join(OUT, "optimizer_accuracy_and_schedules.png"))

# %% [markdown]
# ## Part D – Overfitting and regularization
#
# To make overfitting visible we deliberately use a **small training set** (stratified subset of the
# training subset) and a **large MLP** (784-512-512-10, ≈ 670k parameters) trained for many epochs with
# Adam (lr = 0.001). Validation and test sets are unchanged. Five variants are compared with the same
# seed and epoch budget:
#
# 1. **Baseline** – no regularization.
# 2. **Dropout** (p = 0.4) after each hidden layer – randomly zeroes activations, preventing co-adaptation.
# 3. **L2** (λ = 1e-3) – adds $\frac{\lambda}{2}\sum W^2$ to the loss, shrinking weights toward zero.
# 4. **Data augmentation** – random ±2 px shifts and horizontal flips create new training views.
# 5. **Combined** – dropout 0.3 + L2 5e-4 + augmentation.

# %%
small_idx = []
for c in range(10):
    small_idx += list(np.where(ytr == c)[0][: CFG["overfit_n"] // 10])
small_idx = torch.tensor(small_idx, device=DEVICE)
SMALL = (DATA["train"][0][small_idx], DATA["train"][1][small_idx])
OE = CFG["overfit_epochs"]
REG_VARIANTS = {
    "Baseline": dict(dropout=0.0, l2=0.0, augment=False),
    "Dropout": dict(dropout=0.4, l2=0.0, augment=False),
    "L2": dict(dropout=0.0, l2=1e-3, augment=False),
    "Data augmentation": dict(dropout=0.0, l2=0.0, augment=True),
    "Combined": dict(dropout=0.3, l2=5e-4, augment=True),
}
print(f"Overfitting study: {len(SMALL[1])} training images, {OE} epochs, MLP 784-512-512-10")
reg_hist = {}
for name, v in REG_VARIANTS.items():
    set_seed(SEED)
    model = MLP(hidden=(512, 512), dropout=v["dropout"]).to(DEVICE)
    h = train(model, torch.optim.Adam(model.parameters(), lr=1e-3), OE, SMALL, l2=v["l2"], augment=v["augment"],
              batch_size=64)
    te_loss, te_acc = evaluate(model, *DATA["test"])
    reg_hist[name] = h
    METRICS.append({"section": "D_regularization", "experiment": name, "optimizer": "Adam", "lr": 1e-3,
                    "epochs": OE, "batch_size": 64, "train_size": len(SMALL[1]), "params": count_parameters(model),
                    "dropout": v["dropout"], "l2": v["l2"], "augment": v["augment"],
                    "final_train_loss": h["train_loss"][-1], "final_train_acc": h["train_acc"][-1],
                    "final_val_loss": h["val_loss"][-1], "final_val_acc": h["val_acc"][-1],
                    "min_val_loss": min(h["val_loss"]), "generalization_gap": h["train_acc"][-1] - h["val_acc"][-1],
                    "test_loss": te_loss, "test_acc": te_acc, "train_time_s": h["time"], "seed": SEED})
    print(f"{name:18s} train_acc={h['train_acc'][-1]:.4f} val_acc={h['val_acc'][-1]:.4f} "
          f"gap={h['train_acc'][-1]-h['val_acc'][-1]:.4f} final_val_loss={h['val_loss'][-1]:.4f} "
          f"(min {min(h['val_loss']):.4f}) test_acc={te_acc:.4f}")

# %% tags=["shot:program_01_regularization"]
hb = reg_hist["Baseline"]
fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
plot_curves(axes[0], {"Training loss": hb["train_loss"], "Validation loss": hb["val_loss"]}, "Epoch",
            "Cross-entropy loss", "Baseline MLP: loss")
best_ep = int(np.argmin(hb["val_loss"])) + 1
axes[0].axvline(best_ep, color="#666666", linestyle="--", linewidth=1)
axes[0].annotate(f"min val loss (epoch {best_ep})", (best_ep, min(hb["val_loss"])), xytext=(8, 25),
                 textcoords="offset points", fontsize=9, color="#666666")
plot_curves(axes[1], {"Training accuracy": hb["train_acc"], "Validation accuracy": hb["val_acc"]}, "Epoch",
            "Accuracy", "Baseline MLP: accuracy")
fig.suptitle(f"Program 1D – Overfitting demonstration ({len(SMALL[1])} training images, no regularization)")
fig.tight_layout()
save_fig(fig, os.path.join(OUT, "overfitting_demo.png"))

reg_df = pd.DataFrame([m for m in METRICS if m["section"] == "D_regularization"])
fig, axes = plt.subplots(1, 3, figsize=(18, 4.6))
plot_curves(axes[0], {k: v["val_loss"] for k, v in reg_hist.items()}, "Epoch", "Validation loss (cross-entropy)",
            "Validation loss per regularization variant")
x = np.arange(len(reg_df))
axes[1].bar(x - 0.2, reg_df["final_train_acc"], width=0.4, label="Training accuracy", color=color(0),
            edgecolor="white", linewidth=1.5)
axes[1].bar(x + 0.2, reg_df["final_val_acc"], width=0.4, label="Validation accuracy", color=color(1),
            edgecolor="white", linewidth=1.5)
axes[1].set_xticks(x, reg_df["experiment"], rotation=20, ha="right"); axes[1].set_ylim(0.7, 1.1)
axes[1].set_ylabel("Accuracy"); axes[1].set_title("Final train vs validation accuracy")
axes[1].legend(loc="upper center", ncol=2)
axes[1].grid(axis="x", visible=False)
bar_compare(axes[2], reg_df["experiment"], reg_df["test_acc"], "Test accuracy", "Test accuracy (held-out)",
            fmt="{:.4f}", ylim=(reg_df["test_acc"].min() - 0.03, reg_df["test_acc"].max() + 0.015))
fig.suptitle("Program 1D – Dropout, L2 regularization and data augmentation")
fig.tight_layout()
save_fig(fig, os.path.join(OUT, "regularization_comparison.png"))
print(reg_df[["experiment", "final_train_acc", "final_val_acc", "generalization_gap", "final_val_loss",
              "min_val_loss", "test_acc"]].round(4).to_string(index=False))

# %% [markdown]
# ## Part E – Early stopping
# Early stopping monitors the **validation loss** after every epoch, keeps a copy of the best
# weights, and stops when the validation loss has not improved for `patience = 5` epochs. The best
# weights are then **restored** before evaluating on the test set. We apply it to the baseline and the
# combined-regularization MLP from Part D (same data, maximum epochs = the Part D budget).

# %% tags=["shot:program_01_early_stopping"]
es_hist = {}
for name in ["Baseline", "Combined"]:
    v = REG_VARIANTS[name]
    set_seed(SEED)
    model = MLP(hidden=(512, 512), dropout=v["dropout"]).to(DEVICE)
    h = train(model, torch.optim.Adam(model.parameters(), lr=1e-3), OE, SMALL, l2=v["l2"], augment=v["augment"],
              batch_size=64, patience=5)
    tr_loss, tr_acc = evaluate(model, *SMALL)
    va_loss, va_acc = evaluate(model, *DATA["val"])
    te_loss, te_acc = evaluate(model, *DATA["test"])
    es_hist[name] = h
    row = {"section": "E_early_stopping", "experiment": f"{name} + early stopping", "optimizer": "Adam", "lr": 1e-3,
           "epochs": len(h["val_loss"]), "max_epochs": OE, "patience": 5, "batch_size": 64,
           "train_size": len(SMALL[1]), "best_epoch": h["best_epoch"], "best_val_loss": h["best_val_loss"],
           "final_train_loss": tr_loss, "final_train_acc": tr_acc, "final_val_loss": va_loss,
           "final_val_acc": va_acc, "test_loss": te_loss, "test_acc": te_acc, "train_time_s": h["time"], "seed": SEED}
    METRICS.append(row)
    print(f"{name}: stopped after {len(h['val_loss'])} epochs | best epoch {h['best_epoch']} | best val loss "
          f"{h['best_val_loss']:.4f} | restored model -> train acc {tr_acc:.4f}, val acc {va_acc:.4f}, test acc {te_acc:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
for ax, name in zip(axes, es_hist):
    h = es_hist[name]
    plot_curves(ax, {"Training loss": h["train_loss"], "Validation loss": h["val_loss"]}, "Epoch",
                "Cross-entropy loss", f"{name}: early stopping (patience 5)")
    ax.axvline(h["best_epoch"], color="#666666", linestyle="--", linewidth=1)
    ax.annotate(f"best epoch {h['best_epoch']} (weights restored)", (h["best_epoch"], h["best_val_loss"]),
                xytext=(8, 30), textcoords="offset points", fontsize=9, color="#666666")
fig.suptitle("Program 1E – Early stopping on validation loss")
fig.tight_layout()
save_fig(fig, os.path.join(OUT, "early_stopping.png"))

# %% [markdown]
# ## Part F – Plain MLP vs Residual MLP
#
# Both networks have the **same number of linear layers and parameters**: an input projection
# 784→128, *L* hidden 128→128 layers, and a 128→10 classifier.
# * **Plain MLP**: `h = ReLU(W h)` repeated *L* times.
# * **Residual MLP**: the *L* layers are grouped into *L/2* residual blocks
#   `h = ReLU(h + W2·ReLU(W1 h))` – the identity skip connection lets gradients flow directly to earlier layers.
#
# Both use default PyTorch initialisation, the same seed, SGD + momentum (lr 0.01), batch 128 and the
# same epochs. We repeat the comparison for two depths to see how the gap changes as the network gets deeper.

# %%
class PlainMLP(nn.Module):
    def __init__(self, depth, width=128):
        super().__init__()
        self.inp = nn.Linear(784, width)
        self.hidden = nn.ModuleList([nn.Linear(width, width) for _ in range(depth)])
        self.out = nn.Linear(width, 10)

    def forward(self, x):
        h = F.relu(self.inp(x.flatten(1)))
        for layer in self.hidden:
            h = F.relu(layer(h))
        return self.out(h)


class ResidualMLP(nn.Module):
    def __init__(self, depth, width=128):
        super().__init__()
        assert depth % 2 == 0
        self.inp = nn.Linear(784, width)
        self.hidden = nn.ModuleList([nn.Linear(width, width) for _ in range(depth)])
        self.out = nn.Linear(width, 10)

    def forward(self, x):
        h = F.relu(self.inp(x.flatten(1)))
        for i in range(0, len(self.hidden), 2):
            h = F.relu(h + self.hidden[i + 1](F.relu(self.hidden[i](h))))  # skip connection
        return self.out(h)


res_hist = {}
RE = CFG["res_epochs"]
for depth in CFG["depths"]:
    for name, cls in [("Plain", PlainMLP), ("Residual", ResidualMLP)]:
        set_seed(SEED)
        model = cls(depth).to(DEVICE)
        h = train(model, torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9), RE, DATA["train"])
        te_loss, te_acc = evaluate(model, *DATA["test"])
        key = f"{name} MLP (depth {depth})"
        res_hist[key] = h
        thr = 0.80
        reach = next((i + 1 for i, a in enumerate(h["val_acc"]) if a >= thr), None)
        METRICS.append({"section": "F_plain_vs_residual", "experiment": key, "optimizer": "SGD+Momentum",
                        "lr": 0.01, "epochs": RE, "batch_size": BATCH, "train_size": len(ytr), "depth": depth,
                        "params": count_parameters(model), "final_train_loss": h["train_loss"][-1],
                        "final_train_acc": h["train_acc"][-1], "final_val_loss": h["val_loss"][-1],
                        "final_val_acc": h["val_acc"][-1], "epochs_to_80pct_val_acc": reach,
                        "test_loss": te_loss, "test_acc": te_acc, "train_time_s": h["time"], "seed": SEED})
        print(f"{key:28s} params={count_parameters(model):,} train_loss={h['train_loss'][-1]:.4f} "
              f"val_acc={h['val_acc'][-1]:.4f} test_acc={te_acc:.4f} epochs_to_80%={reach} time={h['time']:.1f}s")

# %% tags=["shot:program_01_residual"]
res_df = pd.DataFrame([m for m in METRICS if m["section"] == "F_plain_vs_residual"])
fig, axes = plt.subplots(1, 3, figsize=(18, 4.6))
styles = {k: ("-" if "Residual" in k else "--") for k in res_hist}
cols = {k: color(CFG["depths"].index(int(k.split("depth ")[1].rstrip(")")))) for k in res_hist}
plot_curves(axes[0], {k: v["train_loss"] for k, v in res_hist.items()}, "Epoch", "Training loss (log scale)",
            "Training loss (dashed = plain, solid = residual)", logy=True, styles=styles, colors=cols)
plot_curves(axes[1], {k: v["val_acc"] for k, v in res_hist.items()}, "Epoch", "Validation accuracy",
            "Validation accuracy", styles=styles, colors=cols)
x = np.arange(len(res_df))
bars = axes[2].bar(x, res_df["test_acc"], color=[cols[k] for k in res_df["experiment"]], width=0.6,
                   edgecolor="white", linewidth=2, hatch=[("" if "Residual" in k else "//") for k in res_df["experiment"]])
for b, (acc, t, p) in zip(bars, res_df[["test_acc", "train_time_s", "params"]].values):
    axes[2].text(b.get_x() + b.get_width() / 2, b.get_height(), f"{acc:.3f}\n{t:.1f}s, {int(p)/1e3:.0f}k params",
                 ha="center", va="bottom", fontsize=8.5)
axes[2].set_xticks(x, [k.replace(" MLP", "\nMLP") for k in res_df["experiment"]], fontsize=9)
axes[2].set_ylim(0, 1.05); axes[2].set_ylabel("Test accuracy"); axes[2].grid(axis="x", visible=False)
axes[2].set_title("Test accuracy, training time and parameters")
fig.suptitle("Program 1F – Plain vs residual MLP (same layers, parameters, seed and optimizer)")
fig.tight_layout()
save_fig(fig, os.path.join(OUT, "residual_mlp_comparison.png"))
print(res_df[["experiment", "params", "final_train_loss", "final_val_acc", "test_acc", "epochs_to_80pct_val_acc",
              "train_time_s"]].round(4).to_string(index=False))

# %% [markdown]
# ## Results summary
# All measured values are stored in `outputs/metrics.csv` (one row per experiment, with the exact
# configuration: optimizer, learning rate, schedule, epochs, batch size, training-set size, seed, time).

# %% tags=["shot:program_01_final_metrics"]
for m in METRICS:
    m["run_mode"] = MODE
metrics_df = save_metrics(METRICS, os.path.join(OUT, "metrics.csv"), show=False)
summary = metrics_df[["section", "experiment", "final_train_acc", "final_val_acc", "test_acc", "train_time_s"]]
with pd.option_context("display.width", 200):
    print(summary.round(4).to_string(index=False))
best = metrics_df[metrics_df.section == "C_optimizers"].sort_values("final_val_acc", ascending=False).iloc[0]
print(f"\nBest optimizer/schedule by validation accuracy: {best['experiment']} "
      f"(val {best['final_val_acc']:.4f}, test {best['test_acc']:.4f})")

# %% [markdown]
# ## Conclusion
# * **Gradient descent variants:** Batch GD gives smooth but slow per-epoch progress; SGD makes many noisy
#   updates and gets close to the optimum fastest in epochs but keeps fluctuating with a constant LR;
#   mini-batch GD offers the best trade-off and is what deep-learning frameworks use.
# * **Optimizers & schedules:** with a constant learning rate, plain SGD was the weakest optimizer; momentum and
#   the adaptive methods (RMSprop, Adam, AdamW) reached higher validation accuracy within the same 15 epochs.
#   Decaying the learning rate (step, exponential or cosine) improved SGD, RMSprop, Adam and AdamW, while for
#   SGD + Momentum the schedules made little difference. These conclusions hold for this model, data subset and
#   epoch budget only.
# * **Overfitting & regularization:** with only 2,000 training images the baseline reaches ≈100% training
#   accuracy while its validation loss starts rising after a few epochs – clear overfitting. Data augmentation
#   (strongly) and dropout (slightly) reduced the train–validation gap, and both lowered the final validation loss; L2 with λ = 1e-3 lowered the
#   final validation loss (less over-confident predictions) but did **not** shrink the train–validation accuracy gap
#   or improve validation/test accuracy in this setting; the combined regulariser closed the gap almost entirely
#   but under-fitted within the 60-epoch budget (lower accuracy) – stronger regularization needs longer training.
#   Early stopping picked the epoch of minimum validation loss and restored those weights.
# * **Residual connections:** with identical layers, parameters, seed and optimizer, the residual MLP trained much
#   better than the plain MLP; at depth 24 the plain network failed to learn at all (stuck at chance), while the
#   residual one trained normally, because the identity path keeps the signal and gradients from vanishing.
#
# Exact numbers for every claim are in the printed tables and `outputs/metrics.csv`.
