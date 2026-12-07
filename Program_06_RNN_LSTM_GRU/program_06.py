# %% [markdown]
# # Program 6 – SimpleRNN, LSTM and GRU: Memory, Gradients and Sentiment Classification
#
# **Student:** Tejas Alai  |  **USN:** 1BM25AI442  |  **Branch:** AIML, Third Year B.E.
# **College:** BMS College of Engineering, Bengaluru  |  **Subject:** Deep Learning – Self-Learning Component (CE)
#
# **Objective.** Compare SimpleRNN, LSTM and GRU on a synthetic memory task. Investigate vanishing/exploding
# gradients and gradient clipping. Extend a sentiment classifier (IMDB) to stacked and bidirectional recurrent
# layers with masking for padded sequences, and compare performance, parameter count and training time.
#
# Framework: PyTorch (`nn.RNN` is the PyTorch equivalent of Keras' `SimpleRNN`).
# Run mode is selected with `DL_RUN_MODE` = `smoke` | `demo` (default) | `full`.

# %% tags=["shot:program_06_execution"]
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
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence

from shared.data_utils import build_vocab, encode, pad_sequences, stratified_split, tokenize
from shared.environment_utils import data_dir, get_device, get_run_mode, print_environment, set_seed
from shared.evaluation_utils import (classification_metrics, count_parameters, get_confusion_matrix,
                                     print_classification_report, save_metrics)
from shared.visualization_utils import PALETTE, color, plot_confusion_matrix, plot_curves, save_fig, set_style

set_style()
SEED = 42
MODE = get_run_mode()
OUT = os.path.join(HERE, "outputs")
os.makedirs(OUT, exist_ok=True)
set_seed(SEED)
print_environment()
DEVICE = get_device()
CONFIGS = {
    "smoke": dict(mem_lengths=[10, 30], mem_train=2000, mem_epochs=2, clip_steps=60, imdb_train=2000,
                  imdb_test=2000, max_len=100, imdb_epochs=1),
    "demo": dict(mem_lengths=[10, 30, 60, 100], mem_train=10000, mem_epochs=20, clip_steps=600, imdb_train=None,
                 imdb_test=None, max_len=256, imdb_epochs=5),
    "full": dict(mem_lengths=[10, 30, 60, 100, 200], mem_train=20000, mem_epochs=40, clip_steps=1500,
                 imdb_train=None, imdb_test=None, max_len=400, imdb_epochs=10),
}
CFG = CONFIGS[MODE]
HIDDEN = 64
print("Configuration:", CFG, "| hidden size:", HIDDEN, "| seed:", SEED)
METRICS = []
CELL_TYPES = {"SimpleRNN": nn.RNN, "LSTM": nn.LSTM, "GRU": nn.GRU}

# %% [markdown]
# ## A. Synthetic memory task
# Each input sequence of length *T* contains random symbols from an alphabet of 8 (one-hot) plus a **marker
# channel**. Exactly one position *p*, drawn uniformly from the first 5 time steps, has marker = 1; the symbol
# at that position is the **target**. All remaining steps are irrelevant distractor symbols. The model reads the
# whole sequence and must output the marked symbol **at the end**, i.e. it must remember information for at
# least *T − 5* steps. Chance accuracy is 1/8 = 12.5%. Difficulty is controlled by *T*.
# The same data (fixed seed per *T*) is used for SimpleRNN, LSTM and GRU.

# %%
N_SYM = 8


def make_memory_data(n, T, seed):
    rng = np.random.default_rng(seed)
    sym = rng.integers(0, N_SYM, size=(n, T))
    pos = rng.integers(0, 5, size=n)
    X = np.zeros((n, T, N_SYM + 1), dtype=np.float32)
    X[np.arange(n)[:, None], np.arange(T)[None], sym] = 1.0
    X[np.arange(n), pos, N_SYM] = 1.0
    y = sym[np.arange(n), pos]
    return torch.tensor(X, device=DEVICE), torch.tensor(y, device=DEVICE)


def memory_split(T):
    return {"train": make_memory_data(CFG["mem_train"], T, SEED + T),
            "val": make_memory_data(1000, T, SEED + 1000 + T),
            "test": make_memory_data(2000, T, SEED + 2000 + T)}


Xs, ys = make_memory_data(2, 12, 0)
print("Example sequence (T=12) – argmax symbol per step / marker channel:")
for i in range(2):
    print("  symbols:", Xs[i, :, :N_SYM].argmax(1).tolist(), " marker:", Xs[i, :, N_SYM].int().tolist(),
          " target:", ys[i].item())


class SeqClassifier(nn.Module):
    """Recurrent layer -> last hidden state -> linear classifier."""

    def __init__(self, cell, input_dim, hidden, n_classes, **kw):
        super().__init__()
        self.cell_name = cell
        self.rnn = CELL_TYPES[cell](input_dim, hidden, batch_first=True, **kw)
        self.fc = nn.Linear(hidden, n_classes)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.fc(out[:, -1])


@torch.no_grad()
def accuracy(model, X, y, bs=1000):
    model.eval()
    pred = torch.cat([model(X[i:i + bs]).argmax(1) for i in range(0, len(y), bs)])
    return (pred == y).float().mean().item()


def train_memory(model, data, epochs, lr=2e-3, bs=128, clip=1.0):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xt, yt = data["train"]
    hist = {"train_loss": [], "val_acc": [], "grad_norm": []}
    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(yt), device=DEVICE)
        losses, norms = [], []
        for i in range(0, len(yt), bs):
            b = perm[i:i + bs]
            loss = F.cross_entropy(model(Xt[b]), yt[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norms.append(torch.nn.utils.clip_grad_norm_(model.parameters(), clip).item())
            opt.step()
            losses.append(loss.item())
        hist["train_loss"].append(np.mean(losses)); hist["grad_norm"].append(np.mean(norms))
        hist["val_acc"].append(accuracy(model, *data["val"]))
    hist["time"] = time.perf_counter() - t0
    return hist

# %% [markdown]
# ## B. The three recurrent architectures
# * **SimpleRNN:** $h_t=\tanh(W_x x_t + W_h h_{t-1} + b)$ – one weight matrix pair, no gating. Gradients are
#   multiplied by $W_h^\top\,\mathrm{diag}(1-h_t^2)$ at every step, so they shrink or grow geometrically.
# * **LSTM:** a separate **cell state** $c_t = f_t\odot c_{t-1} + i_t\odot \tilde c_t$ with input, forget and
#   output gates. The additive update lets gradients flow over long spans when $f_t\approx 1$ (4 weight blocks).
# * **GRU:** update gate $z_t$ and reset gate $r_t$; $h_t=(1-z_t)\odot h_{t-1} + z_t\odot\tilde h_t$ – also an
#   additive (interpolating) path with 3 weight blocks, i.e. fewer parameters than the LSTM.
#
# Identical conditions for all three: hidden size 64, Adam (lr 0.002), batch 128, gradient clipping at norm
# 1.0 (applied equally), same epochs, same data and the same seed.

# %% tags=["shot:program_06_memory_task"]
mem_hist = {}
for T in CFG["mem_lengths"]:
    data = memory_split(T)
    for cell in CELL_TYPES:
        set_seed(SEED)
        model = SeqClassifier(cell, N_SYM + 1, HIDDEN, N_SYM).to(DEVICE)
        h = train_memory(model, data, CFG["mem_epochs"])
        te = accuracy(model, *data["test"])
        mem_hist[(cell, T)] = h
        METRICS.append({"section": "A_memory_task", "model": cell, "seq_len": T, "params": count_parameters(model),
                        "epochs": CFG["mem_epochs"], "batch_size": 128, "lr": 2e-3, "clip": 1.0, "hidden": HIDDEN,
                        "train_size": CFG["mem_train"], "final_train_loss": h["train_loss"][-1],
                        "best_val_acc": max(h["val_acc"]), "test_accuracy": te, "train_time_s": h["time"],
                        "seed": SEED, "run_mode": MODE})
        print(f"T={T:4d} {cell:9s} params={count_parameters(model):6,} final_loss={h['train_loss'][-1]:.4f} "
              f"best_val_acc={max(h['val_acc']):.4f} test_acc={te:.4f} time={h['time']:.1f}s")

mem_df = pd.DataFrame([m for m in METRICS if m["section"] == "A_memory_task"])
print(mem_df.pivot(index="seq_len", columns="model", values="test_accuracy")[list(CELL_TYPES)].round(4))

fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
MEM_STYLE = {"SimpleRNN": dict(marker="o", markersize=9, linestyle="-"),
             "LSTM": dict(marker="s", markersize=11, linestyle="-"),
             "GRU": dict(marker="o", markersize=6, linestyle="--")}   # GRU drawn on top, dashed, so equal values stay visible
for i, cell in enumerate(CELL_TYPES):
    d = mem_df[mem_df.model == cell]
    axes[0].plot(d.seq_len, d.test_accuracy, label=cell, color=color(i), **MEM_STYLE[cell])
axes[0].axhline(1 / N_SYM, color="#666666", linestyle="--", linewidth=1)
axes[0].text(CFG["mem_lengths"][0], 1 / N_SYM + 0.02, "chance (12.5%)", color="#666666", fontsize=9)
axes[0].set_xlabel("Sequence length T (memory span ≈ T − 5 steps)"); axes[0].set_ylabel("Test accuracy")
axes[0].set_ylim(0, 1.05); axes[0].set_title("Test accuracy vs sequence length"); axes[0].legend()
Tmid = CFG["mem_lengths"][1]   # the length where the architectures differ most in the demo run
plot_curves(axes[1], {c: mem_hist[(c, Tmid)]["val_acc"] for c in CELL_TYPES}, "Epoch", "Validation accuracy",
            f"Validation accuracy during training (T = {Tmid})", styles={"GRU": "--"})
axes[1].set_ylim(0, 1.05)
fig.suptitle("Program 6A – Synthetic memory task: SimpleRNN vs LSTM vs GRU")
fig.tight_layout()
save_fig(fig, os.path.join(OUT, "memory_task_comparison.png"))

# %% [markdown]
# ## C. Vanishing and exploding gradients
#
# **C.1 Controlled experiment.** For a recurrent map $h_t=\phi(W_h h_{t-1}+W_x x_t)$ the gradient reaching step
# *t* from a loss at step *T* is a product of *T − t* Jacobians $W_h^\top\mathrm{diag}(\phi'(\cdot))$. We set
# $W_h = s\cdot Q$ with $Q$ a random orthogonal matrix (all singular values = *s*), feed 100 steps of small random
# inputs, put the loss on $h_T$ only, and measure $\|\partial L/\partial h_t\|$ for every *t* with autograd.
# With a linear activation the norm should scale exactly as $s^{T-t}$; with tanh, saturation adds extra shrinkage.
#
# **C.2 Architectures.** The same measurement for the SimpleRNN, LSTM and GRU of Part A (T = 100), using
# step-by-step unrolled cells (`nn.RNNCell`/`LSTMCell`/`GRUCell` loaded with the trained weights), both at
# initialisation and after training.

# %% tags=["shot:program_06_gradient_analysis"]
def controlled_grad_norms(scale, act, T=100, H=64, seed=SEED):
    g = torch.Generator().manual_seed(seed)
    dt = torch.float64                           # float64 so that 0.5^99 and 1.5^99 stay representable
    Q, _ = torch.linalg.qr(torch.randn(H, H, generator=g, dtype=dt))
    Wh, Wx = scale * Q, torch.randn(H, 8, generator=g, dtype=dt) * 0.1
    x = torch.randn(32, T, 8, generator=g, dtype=dt) * 0.5
    h = torch.zeros(32, H, dtype=dt, requires_grad=True)   # leaf: makes every later h_t part of the graph
    hs = []
    for t in range(T):
        h = act(h @ Wh.T + x[:, t] @ Wx.T)
        h.retain_grad(); hs.append(h)
    (hs[-1] ** 2).sum(1).mean().backward()
    return np.array([hh.grad.norm(dim=1).mean().item() for hh in hs])


SCALES = [0.5, 0.9, 1.0, 1.1, 1.5]
ctrl = {act_name: {s: controlled_grad_norms(s, act) for s in SCALES}
        for act_name, act in [("tanh", torch.tanh), ("linear", lambda z: z)]}


def unrolled_grad_norms(model, X, y):
    """||dL/dh_t|| for every step using a cell-by-cell unroll that shares the trained weights."""
    rnn = model.rnn
    cell = {"SimpleRNN": nn.RNNCell, "LSTM": nn.LSTMCell, "GRU": nn.GRUCell}[model.cell_name](
        rnn.input_size, rnn.hidden_size).to(DEVICE)
    cell.load_state_dict({"weight_ih": rnn.weight_ih_l0, "weight_hh": rnn.weight_hh_l0,
                          "bias_ih": rnn.bias_ih_l0, "bias_hh": rnn.bias_hh_l0})
    h = torch.zeros(len(y), rnn.hidden_size, device=DEVICE)
    c = torch.zeros_like(h)
    hs = []
    for t in range(X.shape[1]):
        if model.cell_name == "LSTM":
            h, c = cell(X[:, t], (h, c))
        else:
            h = cell(X[:, t], h)
        h.retain_grad(); hs.append(h)
    F.cross_entropy(model.fc(hs[-1]), y).backward()
    return np.array([hh.grad.norm(dim=1).mean().item() for hh in hs])


T_GRAD = CFG["mem_lengths"][-1]
grad_data = memory_split(T_GRAD)
Xg, yg = grad_data["test"][0][:256], grad_data["test"][1][:256]
arch_grads = {}
for cell in CELL_TYPES:
    for stage in ["init", "trained"]:
        set_seed(SEED)
        model = SeqClassifier(cell, N_SYM + 1, HIDDEN, N_SYM).to(DEVICE)
        if stage == "trained":
            train_memory(model, grad_data, CFG["mem_epochs"])
        arch_grads[(cell, stage)] = unrolled_grad_norms(model, Xg, yg)

rows = []
for (cell, stage), gn in arch_grads.items():
    rows.append({"section": "C_gradients", "model": cell, "stage": stage, "seq_len": T_GRAD,
                 "grad_norm_last_step": gn[-1], "grad_norm_first_step": gn[0],
                 "ratio_first_to_last": gn[0] / gn[-1], "run_mode": MODE})
for act_name, d in ctrl.items():
    for s, gn in d.items():
        rows.append({"section": "C_gradients_controlled", "model": f"{act_name} RNN, scale {s}", "seq_len": 100,
                     "grad_norm_last_step": gn[-1], "grad_norm_first_step": gn[0],
                     "ratio_first_to_last": gn[0] / gn[-1], "run_mode": MODE})
METRICS.extend(rows)
grad_df = pd.DataFrame(rows)
print(grad_df[["model", "stage", "grad_norm_last_step", "grad_norm_first_step", "ratio_first_to_last"]]
      .to_string(index=False, float_format=lambda v: f"{v:.3e}"))

fig, axes = plt.subplots(2, 2, figsize=(15, 9))
for ax, act_name in zip(axes[0], ["tanh", "linear"]):
    for i, s in enumerate(SCALES):
        gn = ctrl[act_name][s]
        ax.plot(np.arange(1, 101), gn, label=f"s = {s}", color=color(i))
    ax.set_yscale("log"); ax.set_xlabel("Time step t (loss at t = 100)"); ax.set_ylabel("||dL/dh_t|| (log scale)")
    ax.set_title(f"Controlled: {act_name} RNN with W_h = s·Q"); ax.legend(ncol=3)
for ax, stage in zip(axes[1], ["init", "trained"]):
    for i, cell in enumerate(CELL_TYPES):
        ax.plot(np.arange(1, T_GRAD + 1), arch_grads[(cell, stage)], label=cell, color=color(i))
    ax.set_yscale("log"); ax.set_xlabel(f"Time step t (loss at t = {T_GRAD})"); ax.set_ylabel("||dL/dh_t|| (log scale)")
    ax.set_title(f"Memory task, T = {T_GRAD}: gradients {'at initialisation' if stage == 'init' else 'after training'}")
    ax.axvspan(1, 5, color="#f2a600", alpha=0.12)
    ax.text(1.5, ax.get_ylim()[0] * 3, "target\nregion", fontsize=8.5, color="#666666")
    ax.legend()
fig.suptitle("Program 6C – Gradient magnitude across time: vanishing and exploding gradients")
fig.tight_layout()
save_fig(fig, os.path.join(OUT, "gradient_analysis.png"))

# %% [markdown]
# ## D. Gradient clipping
# A tanh SimpleRNN whose recurrent weights are initialised as $2.0\cdot Q$ ($Q$ orthogonal, so all singular
# values are 2 – far above 1) is trained with plain SGD and a large learning rate (0.5) on the memory task with
# T = 10 (short enough that a SimpleRNN can learn it) – a setting prone to gradient spikes. For each of three seeds
# we train twice from the **same initial weights and batches**: without clipping and with global-norm clipping
# (`clip_grad_norm_`, max norm 1.0). This setting was chosen after a small pilot sweep, reported in the README. Clipping rescales the whole gradient vector
# $g \leftarrow g\cdot\min(1, \tau/\|g\|)$ – it keeps the direction but bounds the step size.

# %% tags=["shot:program_06_clipping"]
CLIP_T, CLIP_SCALE, CLIP_LR = 10, 2.0, 0.5


def clipping_run(clip, steps, T=CLIP_T, seed=SEED):
    set_seed(seed)
    data = memory_split(T)
    model = SeqClassifier("SimpleRNN", N_SYM + 1, HIDDEN, N_SYM).to(DEVICE)
    with torch.no_grad():
        Q, _ = torch.linalg.qr(torch.randn(HIDDEN, HIDDEN, device=DEVICE))
        model.rnn.weight_hh_l0.copy_(CLIP_SCALE * Q)
    opt = torch.optim.SGD(model.parameters(), lr=CLIP_LR)
    Xt, yt = data["train"]
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    log = {"loss": [], "grad_norm": []}
    for step in range(steps):
        b = torch.randint(0, len(yt), (128,), device=DEVICE, generator=g)
        loss = F.cross_entropy(model(Xt[b]), yt[b])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        total = torch.nn.utils.clip_grad_norm_(model.parameters(), clip if clip else float("inf"))
        log["loss"].append(loss.item()); log["grad_norm"].append(total.item())
        if not torch.isfinite(loss):
            print(f"  [clip={clip}] loss became non-finite at step {step}; stopping this run")
            break
        opt.step()
    acc = accuracy(model, *data["test"]) if np.isfinite(log["loss"][-1]) else float("nan")
    return log, acc


clip_logs = {}
for seed in [SEED, SEED + 1, SEED + 2]:
    for label, clip in [("No clipping", None), ("Clipping (max norm 1.0)", 1.0)]:
        log, acc = clipping_run(clip, CFG["clip_steps"], seed=seed)
        gn = np.array(log["grad_norm"]); ls = np.array(log["loss"])
        if seed == SEED:
            clip_logs[label] = log
        finite = np.isfinite(gn)
        tail = ls[-50:][np.isfinite(ls[-50:])]
        METRICS.append({"section": "D_clipping", "model": f"SimpleRNN (tanh, W_h={CLIP_SCALE}Q)", "variant": label,
                        "seed": seed, "seq_len": CLIP_T, "optimizer": "SGD", "lr": CLIP_LR, "steps_run": len(ls),
                        "max_grad_norm": gn[finite].max(), "median_grad_norm": np.median(gn[finite]),
                        "steps_with_grad_norm_gt_10": int((gn > 10).sum()),
                        "mean_loss_last_50_steps": tail.mean() if len(tail) else float("nan"),
                        "nonfinite_loss": bool(not np.isfinite(ls).all()), "test_accuracy": acc, "run_mode": MODE})
        print(f"seed {seed} {label:24s} steps={len(ls)} max_grad_norm={gn[finite].max():.3e} "
              f"steps_norm>10={int((gn > 10).sum()):3d} mean_loss_last50={METRICS[-1]['mean_loss_last_50_steps']:.4f} "
              f"test_acc={acc:.4f}")
clip_df = pd.DataFrame([m for m in METRICS if m["section"] == "D_clipping"])
print("\nMean over 3 seeds:")
print(clip_df.groupby("variant")[["max_grad_norm", "steps_with_grad_norm_gt_10", "mean_loss_last_50_steps",
                                  "test_accuracy"]].mean().round(4).to_string())

fig, axes = plt.subplots(1, 2, figsize=(15, 4.6))
for i, (label, log) in enumerate(clip_logs.items()):
    ls = np.array(log["loss"], dtype=float)
    axes[0].plot(np.arange(len(ls)), np.where(np.isfinite(ls), ls, np.nan), label=label, color=color(i), linewidth=1.3)
    axes[1].plot(np.arange(len(ls)), log["grad_norm"], label=label, color=color(i), linewidth=1.1)
axes[0].set_yscale("log"); axes[0].set_xlabel("Training step"); axes[0].set_ylabel("Training loss (log scale)")
axes[0].set_title("Training loss"); axes[0].legend()
axes[1].axhline(1.0, color="#666666", linestyle="--", linewidth=1); axes[1].text(5, 1.3, "clip threshold", fontsize=9,
                                                                                   color="#666666")
axes[1].set_yscale("log"); axes[1].set_xlabel("Training step")
axes[1].set_ylabel("Global gradient norm before clipping (log)"); axes[1].set_title("Gradient norm"); axes[1].legend()
fig.suptitle(f"Program 6D – Training with and without gradient clipping (tanh SimpleRNN, W_h = {CLIP_SCALE}·Q, "
             f"SGD lr {CLIP_LR}, T = {CLIP_T}, seed {SEED})")
fig.tight_layout()
save_fig(fig, os.path.join(OUT, "clipping_comparison.png"))

# %% [markdown]
# ## E. IMDB sentiment classification with masking
# **Dataset.** IMDB movie reviews (`stanfordnlp/imdb` on the Hugging Face Hub): 25,000 training and 25,000 test
# reviews, balanced positive/negative. A stratified 10% of the training split is held out for validation.
#
# **Preprocessing.** HTML tags (`<br />`) removed, lower-cased, regex word tokenisation; vocabulary of the
# 20,000 most frequent training words (index 0 = pad, 1 = unk); each review keeps its **last** `max_len`
# tokens (reviews usually end with the verdict) and is post-padded. Labels: 0 = negative, 1 = positive.
#
# **Masking.** The embedding uses `padding_idx=0` (pad vector fixed at zero) and the padded batch is converted
# with `pack_padded_sequence(lengths)`, so the recurrent layers run **only over real tokens**: the final hidden
# state is taken after each review's last real token, and the backward direction of a bidirectional layer starts
# at the last real token rather than at padding.

# %% tags=["shot:program_06_imdb_dataset"]
from datasets import load_dataset

imdb = load_dataset("stanfordnlp/imdb", cache_dir=os.path.join(data_dir(), "hf_cache"))
print(imdb)
tr_text_all = np.array(imdb["train"]["text"], dtype=object); tr_y_all = np.array(imdb["train"]["label"])
te_text = np.array(imdb["test"]["text"], dtype=object); te_y = np.array(imdb["test"]["label"])
tr_idx, va_idx = stratified_split(tr_y_all, 0.1, SEED)
rng = np.random.default_rng(SEED)
if CFG["imdb_train"]:
    tr_idx = rng.permutation(tr_idx)[:CFG["imdb_train"]]
    sel = rng.permutation(len(te_y))[:CFG["imdb_test"]]
    te_text, te_y = te_text[sel], te_y[sel]
tok_tr = [tokenize(t) for t in tr_text_all[tr_idx]]
tok_va = [tokenize(t) for t in tr_text_all[va_idx]]
tok_te = [tokenize(t) for t in te_text]
vocab = build_vocab(tok_tr, max_size=20000, min_freq=2)
lens = np.array([len(t) for t in tok_tr])
print(f"train={len(tok_tr)} val={len(tok_va)} test={len(tok_te)} | vocab={len(vocab)} | tokens/review: "
      f"mean {lens.mean():.0f}, median {np.median(lens):.0f}, 90th pct {np.percentile(lens, 90):.0f} | "
      f"max_len={CFG['max_len']} ({np.mean(lens > CFG['max_len'])*100:.1f}% of reviews truncated)")
print("Example:", tr_text_all[tr_idx[0]][:150], "... label =", tr_y_all[tr_idx[0]])


def to_tensors(tok, y):
    ids, L = pad_sequences([encode(t[-CFG["max_len"]:], vocab) for t in tok], CFG["max_len"])
    return {"ids": torch.tensor(ids, device=DEVICE), "len": torch.tensor(L), "y": torch.tensor(y, device=DEVICE)}


IMDB = {"train": to_tensors(tok_tr, tr_y_all[tr_idx]), "val": to_tensors(tok_va, tr_y_all[va_idx]),
        "test": to_tensors(tok_te, te_y)}
print("Padded batch shape:", tuple(IMDB["train"]["ids"].shape), "| first lengths:", IMDB["train"]["len"][:8].tolist())


class SentimentRNN(nn.Module):
    def __init__(self, cell, vocab_size, emb=100, hidden=HIDDEN, layers=1, bidirectional=False, use_packing=True):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=0)
        self.rnn = CELL_TYPES[cell](emb, hidden, num_layers=layers, bidirectional=bidirectional, batch_first=True,
                                    dropout=0.2 if layers > 1 else 0.0)
        self.cell, self.bi, self.use_packing = cell, bidirectional, use_packing
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(hidden * (2 if bidirectional else 1), 2)

    def forward(self, ids, lengths):
        x = self.emb(ids)
        if self.use_packing:   # masking: the RNN only processes the real tokens of each review
            x = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, h = self.rnn(x)
        h = h[0] if self.cell == "LSTM" else h                       # (layers*dirs, B, H)
        feat = torch.cat([h[-2], h[-1]], dim=1) if self.bi else h[-1]  # top layer (both directions)
        return self.fc(self.drop(feat))

# %% [markdown]
# **Padding / masking demonstration.** We take 4 validation reviews, append 50 extra padding tokens, and compare
# the logits of an (untrained) LSTM classifier with and without packing.

# %% tags=["shot:program_06_masking"]
set_seed(SEED)
demo = SentimentRNN("LSTM", len(vocab)).to(DEVICE).eval()
ids4, len4 = IMDB["val"]["ids"][:4], IMDB["val"]["len"][:4]
ids4_pad = F.pad(ids4, (0, 50))
with torch.no_grad():
    d_packed = (demo(ids4, len4) - demo(ids4_pad, len4)).abs().max().item()
    demo.use_packing = False
    d_naive = (demo(ids4, len4) - demo(ids4_pad, len4)).abs().max().item()
print("Real lengths of the 4 reviews:", len4.tolist())
print(f"WITH masking (packed sequences): max |logit change| after adding 50 pads = {d_packed:.2e}")
print(f"WITHOUT masking (RNN reads the pads): max |logit change| = {d_naive:.2e}")
print("Embedding of <pad> is all zeros:", bool(demo.emb.weight[0].abs().sum() == 0))

# %% [markdown]
# ### Five sentiment classifiers (identical training procedure)
# Embedding 100 → recurrent layer(s) with hidden size 64 → Dropout(0.3) → Dense(2) → Softmax.
# 1. **SimpleRNN** 2. **LSTM** 3. **GRU** 4. **Stacked LSTM** (2 layers, dropout 0.2 between layers)
# 5. **Bidirectional LSTM** (forward + backward final states concatenated).
# All: Adam (lr 0.001), batch 64, gradient clipping at norm 5, same seed, best-validation-epoch weights restored.

# %% tags=["shot:program_06_sentiment_training"]
SENT_MODELS = {
    "SimpleRNN": dict(cell="SimpleRNN"),
    "LSTM": dict(cell="LSTM"),
    "GRU": dict(cell="GRU"),
    "Stacked LSTM (2 layers)": dict(cell="LSTM", layers=2),
    "Bidirectional LSTM": dict(cell="LSTM", bidirectional=True),
}


def batches(d, idx, bs):
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        yield d["ids"][j], d["len"][j.cpu()], d["y"][j]


@torch.no_grad()
def predict_logits(model, d, bs=512):
    model.eval()
    idx = torch.arange(len(d["y"]), device=DEVICE)
    return torch.cat([model(ids, L) for ids, L, _ in batches(d, idx, bs)])


sent_hist, sent_pred, sent_rows = {}, {}, []
for name, kw in SENT_MODELS.items():
    set_seed(SEED)
    model = SentimentRNN(vocab_size=len(vocab), **kw).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    hist = {k: [] for k in ["train_loss", "train_acc", "val_loss", "val_acc", "grad_norm"]}
    best = (-1, None, 0)
    d = IMDB["train"]
    t0 = time.perf_counter()
    for ep in range(1, CFG["imdb_epochs"] + 1):
        model.train()
        perm = torch.randperm(len(d["y"]), device=DEVICE)
        tl, tc, norms = 0.0, 0, []
        for ids, L, y in batches(d, perm, 64):
            out = model(ids, L)
            loss = F.cross_entropy(out, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norms.append(torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0).item())
            opt.step()
            tl += loss.item() * len(y); tc += (out.argmax(1) == y).sum().item()
        vlog = predict_logits(model, IMDB["val"])
        vl = F.cross_entropy(vlog, IMDB["val"]["y"]).item(); va = (vlog.argmax(1) == IMDB["val"]["y"]).float().mean().item()
        for k, v in zip(hist, [tl / len(d["y"]), tc / len(d["y"]), vl, va, float(np.mean(norms))]):
            hist[k].append(v)
        if va > best[0]:
            best = (va, {k: v.detach().clone() for k, v in model.state_dict().items()}, ep)
        print(f"  [{name}] epoch {ep}/{CFG['imdb_epochs']} train_loss={hist['train_loss'][-1]:.4f} "
              f"train_acc={hist['train_acc'][-1]:.4f} val_loss={vl:.4f} val_acc={va:.4f} grad_norm={np.mean(norms):.3f}")
    train_time = time.perf_counter() - t0
    model.load_state_dict(best[1])
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    logits = predict_logits(model, IMDB["test"])
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    infer = time.perf_counter() - t1
    yp = logits.argmax(1).cpu().numpy()
    yt = IMDB["test"]["y"].cpu().numpy()
    from sklearn.metrics import f1_score, precision_score, recall_score
    mt = classification_metrics(yt, yp)
    row = {"section": "E_sentiment", "model": name, "params": count_parameters(model), "epochs": CFG["imdb_epochs"],
           "best_epoch": best[2], "batch_size": 64, "lr": 1e-3, "clip": 5.0, "max_len": CFG["max_len"],
           "train_size": len(d["y"]), "test_size": len(yt), "test_accuracy": mt["accuracy"],
           "test_precision": precision_score(yt, yp), "test_recall": recall_score(yt, yp), "test_f1": f1_score(yt, yp),
           "test_f1_macro": mt["f1_macro"], "best_val_acc": best[0], "val_acc_std_over_epochs": float(np.std(hist["val_acc"])),
           "max_epoch_mean_grad_norm": float(np.max(hist["grad_norm"])), "train_time_s": train_time,
           "inference_ms_per_1k_reviews": infer * 1000 / len(yt) * 1000, "seed": SEED, "run_mode": MODE}
    METRICS.append(row); sent_rows.append(row)
    sent_hist[name], sent_pred[name] = hist, yp
    print(f"==> {name}: test acc {mt['accuracy']:.4f} F1 {row['test_f1']:.4f} params {row['params']:,} "
          f"train {train_time:.1f}s")

# %% [markdown]
# ## F. Performance comparison

# %% tags=["shot:program_06_model_comparison"]
sent_df = pd.DataFrame(sent_rows)
with pd.option_context("display.width", 220):
    print(sent_df[["model", "test_accuracy", "test_precision", "test_recall", "test_f1", "params", "train_time_s",
                   "inference_ms_per_1k_reviews", "best_epoch", "val_acc_std_over_epochs"]].round(4).to_string(index=False))
best_name = sent_df.sort_values("best_val_acc", ascending=False).iloc[0]["model"]
print(f"\nBest model by validation accuracy: {best_name}")
report = print_classification_report(IMDB["test"]["y"].cpu().numpy(), sent_pred[best_name], ["negative", "positive"])
with open(os.path.join(OUT, "classification_report.txt"), "w") as f:
    f.write(f"Model: {best_name}\n\n{report}")

names = list(SENT_MODELS)
short = ["SimpleRNN", "LSTM", "GRU", "Stacked\nLSTM", "Bi-\nLSTM"]
fig, axes = plt.subplots(1, 3, figsize=(18, 4.6))
plot_curves(axes[0], {n: sent_hist[n]["train_acc"] for n in names}, "Epoch", "Training accuracy", "Training accuracy")
plot_curves(axes[1], {n: sent_hist[n]["val_acc"] for n in names}, "Epoch", "Validation accuracy", "Validation accuracy")
bars = axes[2].bar(short, sent_df.test_accuracy, color=PALETTE[0], width=0.55)
for b, v in zip(bars, sent_df.test_accuracy):
    axes[2].text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
axes[2].set_ylim(0.4, 1.0); axes[2].set_ylabel("Test accuracy"); axes[2].set_title("Test accuracy (25k reviews)")
axes[2].grid(axis="x", visible=False)
fig.suptitle("Program 6E – IMDB sentiment classification")
fig.tight_layout()
save_fig(fig, os.path.join(OUT, "sentiment_accuracy.png"))

fig, ax = plt.subplots(figsize=(8.5, 4.4))
bars = ax.bar(short, sent_df.params / 1e3, color=PALETTE[0], width=0.55)
emb_params = len(vocab) * 100
for b, v in zip(bars, sent_df.params):
    ax.text(b.get_x() + b.get_width() / 2, v / 1e3, f"{(v - emb_params)/1e3:.1f}k\nexcl. emb.", ha="center",
            va="bottom", fontsize=8.5)
ax.set_ylabel("Trainable parameters (thousands)"); ax.grid(axis="x", visible=False)
ax.set_title(f"Program 6F – Parameter count (embedding = {emb_params/1e3:.0f}k shared by all)")
save_fig(fig, os.path.join(OUT, "model_parameter_comparison.png"))

fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
bars = axes[0].bar(short, sent_df.train_time_s, color=PALETTE[0], width=0.55)
for b, v in zip(bars, sent_df.train_time_s):
    axes[0].text(b.get_x() + b.get_width() / 2, v, f"{v:.0f}s", ha="center", va="bottom", fontsize=9)
axes[0].set_ylabel(f"Training time, {CFG['imdb_epochs']} epochs (s)"); axes[0].set_title("Training time")
axes[0].grid(axis="x", visible=False)
bars = axes[1].bar(short, sent_df.inference_ms_per_1k_reviews, color=PALETTE[0], width=0.55)
for b, v in zip(bars, sent_df.inference_ms_per_1k_reviews):
    axes[1].text(b.get_x() + b.get_width() / 2, v, f"{v:.0f}", ha="center", va="bottom", fontsize=9)
axes[1].set_ylabel("Inference time per 1,000 reviews (ms)"); axes[1].set_title("Inference time")
axes[1].grid(axis="x", visible=False)
fig.suptitle(f"Program 6F – Training and inference time on {DEVICE.type.upper()}")
fig.tight_layout()
save_fig(fig, os.path.join(OUT, "training_time_comparison.png"))

plot_confusion_matrix(get_confusion_matrix(IMDB["test"]["y"].cpu().numpy(), sent_pred[best_name], 2),
                      ["negative", "positive"], f"Program 6 – IMDB test confusion matrix: {best_name}",
                      os.path.join(OUT, "confusion_matrix.png"), figsize=(5.6, 4.6))

# %% tags=["shot:program_06_final_metrics"]
mdf = save_metrics(METRICS, os.path.join(OUT, "metrics.csv"), show=False)
print(mdf.groupby("section").size().to_string())
print(mdf[mdf.section == "D_clipping"][["variant", "seed", "steps_run", "max_grad_norm", "steps_with_grad_norm_gt_10",
                                        "mean_loss_last_50_steps", "test_accuracy"]].to_string(index=False))

# %% [markdown]
# ## Conclusion
# The tables above (also saved in `outputs/metrics.csv`) give the measured comparison under identical
# conditions: memory-task accuracy as the required memory span grows, gradient norms across time (controlled
# and per architecture), training with and without clipping, and IMDB sentiment performance with parameter
# counts and training/inference times. The interpretation of these measurements is in this program's README;
# the conclusions apply to these tasks, hyper-parameters and training budgets, not to recurrent architectures
# in general.
