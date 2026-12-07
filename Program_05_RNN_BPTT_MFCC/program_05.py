# %% [markdown]
# # Program 5 – Basic RNN and Backpropagation Through Time Using NumPy
#
# **Student:** Tejas Alai  |  **USN:** 1BM25AI442  |  **Branch:** AIML, Third Year B.E.
# **College:** BMS College of Engineering, Bengaluru  |  **Subject:** Deep Learning – Self-Learning Component (CE)
#
# **Objective.** Implement a basic RNN and backpropagation through time (BPTT) using NumPy only, verify the
# gradients numerically, visualise hidden-state evolution, and classify spoken digits (Free Spoken Digit
# Dataset) from prepared MFCC sequences with the NumPy RNN.
#
# No deep-learning framework and no automatic differentiation are used anywhere in this program.
# Run mode is selected with `DL_RUN_MODE` = `smoke` | `demo` (default) | `full`.

# %% tags=["shot:program_05_execution"]
import glob
import os
import sys
import time

try:
    HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    HERE = os.getcwd()
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from shared.data_utils import download_file, extract_zip
from shared.environment_utils import data_dir, get_run_mode, print_environment, set_seed
from shared.evaluation_utils import (classification_metrics, get_confusion_matrix,
                                     print_classification_report, save_metrics)
from shared.visualization_utils import (DIV_CMAP, PALETTE, color, plot_confusion_matrix, plot_curves,
                                        save_fig, set_style)

set_style()
SEED = 42
MODE = get_run_mode()
OUT = os.path.join(HERE, "outputs")
os.makedirs(OUT, exist_ok=True)
set_seed(SEED)
print_environment()
CONFIGS = {
    "smoke": dict(epochs=2, hidden=32, max_files=600, lr_decay_epochs=[]),
    "demo": dict(epochs=60, hidden=64, max_files=None, lr_decay_epochs=[30, 45]),
    "full": dict(epochs=120, hidden=128, max_files=None, lr_decay_epochs=[60, 90]),
}
CFG = CONFIGS[MODE]
LR, BATCH, CLIP = 0.002, 32, 5.0   # LR is halved at each epoch listed in lr_decay_epochs
print("Configuration:", CFG, "| initial lr:", LR, "| batch:", BATCH, "| grad-clip:", CLIP, "| seed:", SEED)

# %% [markdown]
# ## A–C. The RNN model, forward propagation and BPTT
#
# For an input sequence $x_1,\dots,x_T$ ($x_t\in\mathbb R^D$) the vanilla RNN keeps a hidden state
# $h_t\in\mathbb R^H$:
#
# $$a_t = W_{xh}x_t + W_{hh}h_{t-1} + b_h,\qquad h_t=\tanh(a_t),\qquad h_0=\mathbf 0$$
#
# and (many-to-one classification) predicts from the final state: $z = W_{hy}h_T + b_y$,
# $\hat p=\mathrm{softmax}(z)$, with cross-entropy loss $L=-\log \hat p_{y}$ averaged over the batch.
# $h_t$ depends on $h_{t-1}$, which depends on $h_{t-2}$ …, so the hidden state is a running summary of
# everything seen so far; the **same** weights are reused at every time step.
#
# **Variable-length sequences.** Sequences are post-padded; a mask $m_t\in\{0,1\}$ freezes the state on padded
# steps: $h_t = m_t\tanh(a_t) + (1-m_t)h_{t-1}$, so $h_T$ equals the state after the last real frame.
#
# **BPTT.** With $\delta^z = (\hat p - \text{onehot}(y))/B$:
# $\;\partial L/\partial W_{hy} = \delta^{z\top} h_T,\; \partial L/\partial b_y=\sum\delta^z,\;
# g_T = \delta^z W_{hy}$. Then for $t=T,\dots,1$:
#
# $$\delta^a_t = g_t \odot m_t \odot (1-h_t^2),\quad
#   \frac{\partial L}{\partial W_{xh}} \mathrel{+}= \delta^{a\top}_t x_t,\quad
#   \frac{\partial L}{\partial W_{hh}} \mathrel{+}= \delta^{a\top}_t h_{t-1},\quad
#   \frac{\partial L}{\partial b_h} \mathrel{+}= \textstyle\sum\delta^a_t,\quad
#   g_{t-1} = \delta^a_t W_{hh} + g_t\odot(1-m_t)$$
#
# The repeated multiplication by $W_{hh}$ and $(1-h_t^2)$ in $g_{t-1}$ is exactly why gradients can vanish or
# explode over long sequences.

# %%
class NumpyRNN:
    """Many-to-one vanilla RNN (tanh) with softmax output, implemented with NumPy only."""

    def __init__(self, input_dim, hidden_dim, n_classes, seed=SEED, dtype=np.float64):
        rng = np.random.default_rng(seed)
        q, _ = np.linalg.qr(rng.normal(size=(hidden_dim, hidden_dim)))
        self.params = {
            "Wxh": rng.normal(0, np.sqrt(1.0 / input_dim), (hidden_dim, input_dim)).astype(dtype),
            "Whh": (0.9 * q).astype(dtype),                       # scaled orthogonal recurrent weights
            "bh": np.zeros(hidden_dim, dtype=dtype),
            "Why": rng.normal(0, np.sqrt(1.0 / hidden_dim), (n_classes, hidden_dim)).astype(dtype),
            "by": np.zeros(n_classes, dtype=dtype),
        }

    def forward(self, X, mask=None):
        """X: (B, T, D). Returns logits (B, K) and a cache with every hidden state."""
        p = self.params
        B, T, _ = X.shape
        mask = np.ones((B, T), dtype=X.dtype) if mask is None else mask
        H = np.zeros((B, T + 1, p["Whh"].shape[0]), dtype=X.dtype)          # H[:, 0] = h_0 = 0
        A = np.zeros((B, T, p["Whh"].shape[0]), dtype=X.dtype)               # tanh(a_t) (candidate states)
        for t in range(T):                                                   # one time step at a time
            A[:, t] = np.tanh(X[:, t] @ p["Wxh"].T + H[:, t] @ p["Whh"].T + p["bh"])
            m = mask[:, t:t + 1]
            H[:, t + 1] = m * A[:, t] + (1 - m) * H[:, t]
        logits = H[:, T] @ p["Why"].T + p["by"]
        return logits, {"X": X, "H": H, "A": A, "mask": mask}

    @staticmethod
    def softmax(z):
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def loss(self, X, y, mask=None):
        logits, cache = self.forward(X, mask)
        probs = self.softmax(logits)
        return -np.mean(np.log(probs[np.arange(len(y)), y] + 1e-12)), probs, cache

    def backward(self, probs, y, cache):
        """Backpropagation through time. Returns gradients for every parameter and dL/dh_t norms."""
        p = self.params
        X, H, A, mask = cache["X"], cache["H"], cache["A"], cache["mask"]
        B, T, _ = X.shape
        grads = {k: np.zeros_like(v) for k, v in p.items()}
        dz = probs.copy()
        dz[np.arange(B), y] -= 1.0
        dz /= B                                                   # output gradient
        grads["Why"] = dz.T @ H[:, T]
        grads["by"] = dz.sum(axis=0)
        g = dz @ p["Why"]                                         # dL/dh_T
        h_grad_norms = np.zeros(T)
        for t in reversed(range(T)):
            h_grad_norms[t] = np.linalg.norm(g) / B
            m = mask[:, t:t + 1]
            da = g * m * (1.0 - A[:, t] ** 2)                     # through tanh (only real steps)
            grads["Wxh"] += da.T @ X[:, t]
            grads["Whh"] += da.T @ H[:, t]
            grads["bh"] += da.sum(axis=0)
            g = da @ p["Whh"] + g * (1 - m)                       # dL/dh_{t-1}
        return grads, h_grad_norms

# %% [markdown]
# ## D. Numerical gradient verification (finite differences)
# For every parameter entry $\theta_i$ we compute the central difference
# $\;\dfrac{L(\theta_i+\varepsilon)-L(\theta_i-\varepsilon)}{2\varepsilon}\;$ ($\varepsilon=10^{-5}$, float64)
# and compare it with the analytical BPTT gradient using the
# **relative error** $\;\dfrac{|g_a-g_n|}{\max(|g_a|+|g_n|,\,10^{-12})}$.
# A correct implementation typically gives relative errors around $10^{-7}$ or smaller; we use a
# pass threshold of $10^{-5}$. The check uses a small network and a batch that includes a padded (shorter)
# sequence, so the masking logic is verified too.

# %% tags=["shot:program_05_gradient_check"]
def gradient_check(model, X, y, mask, eps=1e-5):
    loss, probs, cache = model.loss(X, y, mask)
    grads, _ = model.backward(probs, y, cache)
    rows, pairs = [], {}
    for name, P in model.params.items():
        num = np.zeros_like(P)
        it = np.nditer(P, flags=["multi_index"])
        for _ in it:
            i = it.multi_index
            old = P[i]
            P[i] = old + eps; lp = model.loss(X, y, mask)[0]
            P[i] = old - eps; lm = model.loss(X, y, mask)[0]
            P[i] = old
            num[i] = (lp - lm) / (2 * eps)
        ana = grads[name]
        abs_err = np.abs(ana - num)
        rel_err = abs_err / np.maximum(np.abs(ana) + np.abs(num), 1e-12)
        pairs[name] = (ana.ravel(), num.ravel())
        rows.append({"parameter": name, "shape": str(P.shape), "max_abs_error": abs_err.max(),
                     "mean_abs_error": abs_err.mean(), "max_rel_error": rel_err.max(),
                     "global_rel_error": np.linalg.norm(ana - num) / (np.linalg.norm(ana) + np.linalg.norm(num)),
                     "passed": bool(rel_err.max() < 1e-5)})
    return pd.DataFrame(rows), pairs, loss


rng = np.random.default_rng(SEED)
gc_model = NumpyRNN(input_dim=4, hidden_dim=6, n_classes=3, seed=1)
Xg = rng.normal(size=(3, 7, 4))
yg = np.array([0, 2, 1])
mask_g = np.ones((3, 7)); mask_g[2, 5:] = 0                     # third sequence has length 5 (padded)
gc_df, gc_pairs, gc_loss = gradient_check(gc_model, Xg, yg, mask_g)
print(f"Loss on the check batch: {gc_loss:.6f}")
print(gc_df.to_string(index=False, float_format=lambda v: f"{v:.3e}"))
print("ALL GRADIENT CHECKS PASSED" if gc_df.passed.all() else "GRADIENT CHECK FAILED")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
axes[0].bar(gc_df.parameter, gc_df.max_rel_error, color=PALETTE[0], width=0.55, label="max relative error")
axes[0].axhline(1e-5, color="#ec4647", linestyle="--", linewidth=1.2, label="pass threshold 1e-5")
axes[0].set_yscale("log"); axes[0].set_ylabel("Relative error (log scale)"); axes[0].set_xlabel("Parameter")
axes[0].set_title("Max relative error per parameter"); axes[0].legend(); axes[0].grid(axis="x", visible=False)
for i, (name, (a, n)) in enumerate(gc_pairs.items()):
    axes[1].scatter(n, a, s=18, color=color(i), label=name, alpha=0.85)
lim = max(np.abs(np.concatenate([np.concatenate(v) for v in gc_pairs.values()]))) * 1.1
axes[1].plot([-lim, lim], [-lim, lim], color="#666666", linewidth=1, linestyle="--")
axes[1].set_xlabel("Numerical gradient (central difference)"); axes[1].set_ylabel("Analytical gradient (BPTT)")
axes[1].set_title("Analytical vs numerical gradients (every entry)"); axes[1].legend(ncol=2)
fig.suptitle("Program 5D – Finite-difference gradient check of the NumPy BPTT implementation")
fig.tight_layout()
save_fig(fig, os.path.join(OUT, "gradient_checking.png"))

# %% [markdown]
# ## E. Hidden-state evolution
# We feed a 2-dimensional toy sequence (channel 1: a slow sine wave; channel 2: a single pulse at t = 10)
# through an RNN with 16 hidden units and record $h_t$ at each step. To show how the hidden state *carries
# information*, we also run the same sequence without the pulse and plot $\|h_t^{\text{pulse}}-h_t^{\text{no pulse}}\|$:
# the pulse changes all later hidden states, and its trace gradually fades.

# %% tags=["shot:program_05_hidden_states"]
T_toy = 40
t_axis = np.arange(T_toy)
toy = np.zeros((1, T_toy, 2))
toy[0, :, 0] = np.sin(2 * np.pi * t_axis / 20)
toy[0, 10, 1] = 3.0
toy_np = toy.copy(); toy_np[0, 10, 1] = 0.0
toy_rnn = NumpyRNN(2, 16, 2, seed=3)
toy_rnn.params["Wxh"] *= 1.5
_, c1 = toy_rnn.forward(toy)
_, c0 = toy_rnn.forward(toy_np)
Hs = c1["H"][0, 1:]
diff = np.linalg.norm(c1["H"][0, 1:] - c0["H"][0, 1:], axis=1)

fig, axes = plt.subplots(2, 2, figsize=(15, 7.6), gridspec_kw={"height_ratios": [1, 1.25]})
axes[0, 0].plot(t_axis, toy[0, :, 0], label="input 1: sine", color=color(0))
axes[0, 0].plot(t_axis, toy[0, :, 1], label="input 2: pulse at t=10", color=color(1))
axes[0, 0].set_xlabel("Time step t"); axes[0, 0].set_ylabel("Input value"); axes[0, 0].set_title("Input sequence")
axes[0, 0].legend()
for i in range(5):
    axes[0, 1].plot(t_axis, Hs[:, i], label=f"h[{i}]", color=color(i), linewidth=1.6)
axes[0, 1].axvline(10, color="#666666", linestyle="--", linewidth=1)
axes[0, 1].set_xlabel("Time step t"); axes[0, 1].set_ylabel("Activation (tanh)")
axes[0, 1].set_title("Evolution of 5 hidden units"); axes[0, 1].legend(ncol=5, fontsize=8.5)
im = axes[1, 0].imshow(Hs.T, aspect="auto", cmap=DIV_CMAP, vmin=-1, vmax=1, interpolation="nearest")
axes[1, 0].set_xlabel("Time step t"); axes[1, 0].set_ylabel("Hidden unit"); axes[1, 0].grid(False)
axes[1, 0].set_title("Hidden-state heatmap h_t (16 units)")
fig.colorbar(im, ax=axes[1, 0], label="h value")
axes[1, 1].plot(t_axis, diff, color=color(0))
axes[1, 1].fill_between(t_axis, diff, color=color(0), alpha=0.12)
axes[1, 1].axvline(10, color="#666666", linestyle="--", linewidth=1)
axes[1, 1].set_xlabel("Time step t"); axes[1, 1].set_ylabel("||h_t(pulse) - h_t(no pulse)||")
axes[1, 1].set_title("Effect of the pulse on later hidden states (memory trace)")
fig.suptitle("Program 5E – Hidden-state evolution of the NumPy RNN")
fig.tight_layout()
save_fig(fig, os.path.join(OUT, "hidden_state_evolution.png"))
print("Hidden-state difference caused by the pulse at t=10, 11, 15, 20, 30, 39:",
      np.round(diff[[10, 11, 15, 20, 30, 39]], 4))

# %% [markdown]
# ## F. Spoken digit classification (Free Spoken Digit Dataset)
#
# **Dataset.** FSDD (github.com/Jakobovski/free-spoken-digit-dataset, CC BY-SA 4.0): 3,000 WAV recordings of
# the digits 0–9 by 6 speakers, 50 recordings per digit per speaker, 8 kHz mono. File names are
# `{digit}_{speaker}_{index}.wav`. It is downloaded automatically below (≈ 20 MB) and cached in `data/`.
#
# **Split (official recommendation).** Recordings with index 0–4 of every speaker/digit form the **test** set
# (300 files); index 5–9 are our **validation** set (300); index 10–49 are the **training** set (2,400).
# Every speaker appears in every split, so this measures generalisation to new utterances, not new speakers.
#
# **Preprocessing.** Load at 8 kHz → trim leading/trailing silence (top_db = 30) → peak-normalise →
# 13 MFCCs (25 ms window, 10 ms hop, n_fft = 256) + 13 delta coefficients = 26 features per frame →
# standardise each feature with **training** mean/std → truncate/post-pad to T frames with a length mask.

# %% tags=["shot:program_05_dataset"]
import librosa

fsdd_root = os.path.join(data_dir(), "fsdd")
zip_path = download_file("https://github.com/Jakobovski/free-spoken-digit-dataset/archive/refs/heads/master.zip",
                         os.path.join(fsdd_root, "fsdd_master.zip"))
rec_dir = os.path.join(fsdd_root, "free-spoken-digit-dataset-master", "recordings")
if not os.path.isdir(rec_dir):
    extract_zip(zip_path, fsdd_root)
files = sorted(glob.glob(os.path.join(rec_dir, "*.wav")))
if CFG["max_files"]:
    files = list(np.random.default_rng(SEED).permutation(files)[:CFG["max_files"]])
meta = pd.DataFrame([dict(zip(["digit", "speaker", "index"], os.path.basename(f)[:-4].split("_")), path=f)
                     for f in files])
meta["digit"] = meta.digit.astype(int); meta["index"] = meta["index"].astype(int)
meta["split"] = np.where(meta["index"] < 5, "test", np.where(meta["index"] < 10, "val", "train"))
print(f"{len(meta)} recordings, speakers: {sorted(meta.speaker.unique())}")
print(meta.groupby("split").size().to_dict(), "| per digit:", meta.digit.value_counts().sort_index().tolist())

SR = 8000
y0, sr0 = librosa.load(meta.path[0], sr=None)
print(f"Example file {os.path.basename(meta.path[0])}: native sampling rate {sr0} Hz, {len(y0)} samples "
      f"({len(y0)/sr0:.3f} s), amplitude range [{y0.min():.3f}, {y0.max():.3f}]")


def extract_features(path):
    audio, _ = librosa.load(path, sr=SR)                  # resample to 8 kHz if necessary
    audio, _ = librosa.effects.trim(audio, top_db=30)
    audio = audio / (np.abs(audio).max() + 1e-8)
    mfcc = librosa.feature.mfcc(y=audio, sr=SR, n_mfcc=13, n_fft=256, win_length=200, hop_length=80)
    delta = librosa.feature.delta(mfcc, width=5, mode="nearest") if mfcc.shape[1] >= 5 else np.zeros_like(mfcc)
    return np.vstack([mfcc, delta]).T.astype(np.float32), len(audio) / SR   # (frames, 26)


t0 = time.time()
feats, durations = zip(*[extract_features(p) for p in meta.path])
meta["frames"] = [f.shape[0] for f in feats]
meta["duration_s"] = durations
print(f"Extracted MFCC+delta features for {len(feats)} files in {time.time()-t0:.1f}s")
print(meta.groupby("split").frames.describe()[["mean", "min", "50%", "max"]].round(1))
T_MAX = int(np.percentile(meta.frames, 95))
print(f"Sequence length T = {T_MAX} frames (95th percentile; longer sequences truncated, shorter ones padded + masked)")

# %% tags=["shot:program_05_mfcc"]
fig, axes = plt.subplots(2, 4, figsize=(17, 6.4))
for j, d in enumerate([0, 3, 7, 9]):
    k = meta.index[(meta.digit == d) & (meta.speaker == meta.speaker.iloc[0])][0] if (
        (meta.digit == d) & (meta.speaker == meta.speaker.iloc[0])).any() else meta.index[meta.digit == d][0]
    audio, _ = librosa.load(meta.path[k], sr=SR)
    axes[0, j].plot(np.arange(len(audio)) / SR, audio, color=color(0), linewidth=0.8)
    axes[0, j].set_title(f"Digit '{d}' ({meta.speaker[k]}) waveform"); axes[0, j].set_xlabel("Time (s)")
    axes[0, j].set_ylabel("Amplitude")
    im = axes[1, j].imshow(feats[k][:, :13].T, aspect="auto", origin="lower", cmap="magma", interpolation="nearest")
    axes[1, j].set_title(f"13 MFCCs ({feats[k].shape[0]} frames, 10 ms hop)"); axes[1, j].grid(False)
    axes[1, j].set_xlabel("Frame"); axes[1, j].set_ylabel("MFCC coefficient")
fig.colorbar(im, ax=axes[1, :].tolist(), fraction=0.02, label="MFCC value")
fig.suptitle("Program 5F – Audio inspection and MFCC features (Free Spoken Digit Dataset)")
save_fig(fig, os.path.join(OUT, "mfcc_visualization.png"))

# %%
tr_mask_rows = meta.split.values == "train"
stack = np.concatenate([f for f, s in zip(feats, tr_mask_rows) if s])
F_MEAN, F_STD = stack.mean(0), stack.std(0) + 1e-6           # training statistics only


def to_sequences(split):
    idx = np.where(meta.split.values == split)[0]
    X = np.zeros((len(idx), T_MAX, 26))
    M = np.zeros((len(idx), T_MAX))
    for r, i in enumerate(idx):
        f = (feats[i][:T_MAX] - F_MEAN) / F_STD
        X[r, :len(f)] = f
        M[r, :len(f)] = 1
    return X, M, meta.digit.values[idx]


SPL = {s: to_sequences(s) for s in ["train", "val", "test"]}
for s, (X, M, y) in SPL.items():
    print(f"{s:5s}: X {X.shape}, mask {M.shape}, labels {np.bincount(y, minlength=10).tolist()}")

# %% [markdown]
# ### Training the NumPy RNN
# Mini-batch training (batch 32) with an **Adam** optimiser written in NumPy (β1 = 0.9, β2 = 0.999,
# initial lr = 0.002, halved at epochs 30 and 45 in demo mode), global gradient-norm clipping at 5.0 to protect
# against exploding gradients, and selection of
# the parameters from the epoch with the best validation accuracy.

# %% tags=["shot:program_05_training"]
class Adam:
    def __init__(self, params, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps, self.t = lr, b1, b2, eps, 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params, grads):
        self.t += 1
        for k in params:
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * grads[k]
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * grads[k] ** 2
            mh = self.m[k] / (1 - self.b1 ** self.t)
            vh = self.v[k] / (1 - self.b2 ** self.t)
            params[k] -= self.lr * mh / (np.sqrt(vh) + self.eps)


def clip_grads(grads, max_norm):
    total = np.sqrt(sum((g ** 2).sum() for g in grads.values()))
    if total > max_norm:
        for k in grads:
            grads[k] *= max_norm / total
    return total


def evaluate(model, X, M, y, batch=256):
    losses, preds = [], []
    for i in range(0, len(y), batch):
        l, p, _ = model.loss(X[i:i + batch], y[i:i + batch], M[i:i + batch])
        losses.append(l * len(y[i:i + batch])); preds.append(p.argmax(1))
    preds = np.concatenate(preds)
    return sum(losses) / len(y), (preds == y).mean(), preds


rnn = NumpyRNN(26, CFG["hidden"], 10, seed=SEED, dtype=np.float64)
opt = Adam(rnn.params, lr=LR)
Xtr, Mtr, ytr = SPL["train"]
hist = {k: [] for k in ["train_loss", "train_acc", "val_loss", "val_acc", "grad_norm"]}
best = (-1, None, 0)
rng = np.random.default_rng(SEED)
t0 = time.perf_counter()
for ep in range(1, CFG["epochs"] + 1):
    if ep in CFG["lr_decay_epochs"]:
        opt.lr *= 0.5
        print(f"epoch {ep}: learning rate halved to {opt.lr:.5f}")
    perm = rng.permutation(len(ytr))
    norms = []
    for i in range(0, len(perm), BATCH):
        b = perm[i:i + BATCH]
        loss, probs, cache = rnn.loss(Xtr[b], ytr[b], Mtr[b])
        grads, _ = rnn.backward(probs, ytr[b], cache)
        norms.append(clip_grads(grads, CLIP))
        opt.step(rnn.params, grads)
    tl, ta, _ = evaluate(rnn, *SPL["train"])
    vl, va, _ = evaluate(rnn, *SPL["val"])
    for k, v in zip(hist, [tl, ta, vl, va, float(np.mean(norms))]):
        hist[k].append(v)
    if va > best[0]:
        best = (va, {k: v.copy() for k, v in rnn.params.items()}, ep)
    if ep == 1 or ep % 5 == 0 or ep == CFG["epochs"]:
        print(f"epoch {ep:3d}/{CFG['epochs']} train_loss={tl:.4f} train_acc={ta:.4f} val_loss={vl:.4f} "
              f"val_acc={va:.4f} mean_grad_norm={np.mean(norms):.3f}")
train_time = time.perf_counter() - t0
rnn.params = best[1]
print(f"Training time {train_time:.1f}s; best validation accuracy {best[0]:.4f} at epoch {best[2]} (parameters restored)")

# %% tags=["shot:program_05_evaluation"]
te_loss, te_acc, te_pred = evaluate(rnn, *SPL["test"])
y_te = SPL["test"][2]
mt = classification_metrics(y_te, te_pred)
print(f"TEST: loss={te_loss:.4f} accuracy={mt['accuracy']:.4f} macro-F1={mt['f1_macro']:.4f}")
report = print_classification_report(y_te, te_pred, [str(d) for d in range(10)])
with open(os.path.join(OUT, "classification_report.txt"), "w") as f:
    f.write(report)
plot_confusion_matrix(get_confusion_matrix(y_te, te_pred, 10), [str(d) for d in range(10)],
                      "Program 5F – Spoken digit test confusion matrix (NumPy RNN)",
                      os.path.join(OUT, "confusion_matrix.png"), figsize=(8, 6.6))

fig, axes = plt.subplots(1, 3, figsize=(18, 4.4))
plot_curves(axes[0], {"Training": hist["train_acc"], "Validation": hist["val_acc"]}, "Epoch", "Accuracy",
            "Accuracy")
axes[0].axvline(best[2], color="#666666", linestyle="--", linewidth=1)
plot_curves(axes[1], {"Training": hist["train_loss"], "Validation": hist["val_loss"]}, "Epoch",
            "Cross-entropy loss", "Loss")
plot_curves(axes[2], {"Mean gradient norm (before clipping)": hist["grad_norm"]}, "Epoch", "Global L2 norm",
            "Gradient norm per epoch")
axes[2].axhline(CLIP, color="#ec4647", linestyle="--", linewidth=1, label="clip threshold")
axes[2].legend()
fig.suptitle(f"Program 5F – NumPy RNN training on FSDD MFCC sequences (H={CFG['hidden']}, T={T_MAX})")
fig.tight_layout()
save_fig(fig, os.path.join(OUT, "training_accuracy.png"))

# %% [markdown]
# ### Hidden-state evolution on a real utterance
# For one test utterance we show the input MFCCs, the trained network's hidden states over time, and the
# class probabilities obtained by applying the output layer to $h_t$ at every step (how the network's
# belief develops as more audio is heard).

# %% tags=["shot:program_05_hidden_mfcc"]
Xte, Mte, _ = SPL["test"]
k = int(np.where(y_te == 7)[0][0])
_, cache = rnn.forward(Xte[k:k + 1], Mte[k:k + 1])
n_real = int(Mte[k].sum())
Hk = cache["H"][0, 1:n_real + 1]
probs_t = NumpyRNN.softmax(Hk @ rnn.params["Why"].T + rnn.params["by"])
fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
axes[0].imshow(Xte[k, :n_real, :13].T, aspect="auto", origin="lower", cmap="magma", interpolation="nearest")
axes[0].set_ylabel("MFCC"); axes[0].set_title(f"Input MFCCs (test utterance of digit {y_te[k]})"); axes[0].grid(False)
im = axes[1].imshow(Hk.T, aspect="auto", cmap=DIV_CMAP, vmin=-1, vmax=1, interpolation="nearest")
axes[1].set_ylabel("Hidden unit"); axes[1].set_title("Hidden states h_t"); axes[1].grid(False)
top = np.argsort(-probs_t[-1])[:4]
for j, c in enumerate(top):
    axes[2].plot(probs_t[:, c], label=f"P(digit {c})", color=color(j))
axes[2].set_xlabel("Frame t"); axes[2].set_ylabel("Probability"); axes[2].legend(ncol=4)
axes[2].set_title("Class probabilities from the output layer applied to h_t")
fig.suptitle("Program 5F – Activation evolution for a spoken digit")
fig.tight_layout()
save_fig(fig, os.path.join(OUT, "hidden_state_mfcc.png"))

# %% tags=["shot:program_05_final_metrics"]
rows = [{"experiment": "gradient_check", "parameter": r.parameter, "max_rel_error": r.max_rel_error,
         "max_abs_error": r.max_abs_error, "passed": r.passed} for r in gc_df.itertuples()]
rows.append({"experiment": "FSDD NumPy RNN", "run_mode": MODE, "hidden": CFG["hidden"], "seq_len_T": T_MAX,
             "features": "13 MFCC + 13 delta", "epochs": CFG["epochs"], "best_epoch": best[2], "batch_size": BATCH,
             "optimizer": "Adam (NumPy)", "lr": LR, "lr_halved_at_epochs": str(CFG["lr_decay_epochs"]),
             "grad_clip": CLIP, "train_size": len(ytr),
             "val_size": len(SPL["val"][2]), "test_size": len(y_te),
             "params": int(sum(v.size for v in rnn.params.values())), "final_train_acc": hist["train_acc"][-1],
             "best_val_acc": best[0], "test_loss": te_loss, "test_accuracy": mt["accuracy"],
             "test_precision_macro": mt["precision_macro"], "test_recall_macro": mt["recall_macro"],
             "test_f1_macro": mt["f1_macro"], "train_time_s": train_time, "seed": SEED})
mdf = save_metrics(rows, os.path.join(OUT, "metrics.csv"), show=False)
print(mdf.iloc[-1].dropna().to_string())

# %% [markdown]
# ## Conclusion
# * A vanilla many-to-one RNN, its forward pass and full BPTT (with sequence masking) were implemented with
#   NumPy only. The analytical gradients of all five parameter tensors agree with central finite differences
#   (relative errors far below the 1e-5 threshold; see the table above).
# * The hidden-state plots show how $h_t$ integrates the input over time: a single input pulse changes every
#   later hidden state, and its influence gradually decays – the short memory of a vanilla RNN.
# * Using MFCC + delta sequences from the Free Spoken Digit Dataset, the NumPy RNN learns to classify spoken
#   digits; measured test accuracy, the per-class report and the confusion matrix are reported above and in
#   `outputs/metrics.csv`. The split keeps speakers shared across splits, so the result measures generalisation
#   to new recordings of known speakers.
