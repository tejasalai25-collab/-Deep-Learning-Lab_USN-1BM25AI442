# %% [markdown]
# # Program 4 – Multi-Kernel 1D CNN for AG News Text Classification
#
# **Student:** Tejas Alai  |  **USN:** 1BM25AI442  |  **Branch:** AIML, Third Year B.E.
# **College:** BMS College of Engineering, Bengaluru  |  **Subject:** Deep Learning – Self-Learning Component (CE)
#
# **Objective.** Build a multi-kernel 1D CNN for AG News text classification and compare it with a
# mean-pooled embedding baseline. Implement one student-designed extension – **character–word feature
# fusion** – and evaluate its contribution through an ablation study (including a robustness test with
# injected spelling errors).
#
# Run mode is selected with `DL_RUN_MODE` = `smoke` | `demo` (default) | `full`.

# %% tags=["shot:program_04_execution"]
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
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from shared.data_utils import (build_vocab, clean_text, encode, pad_sequences, stratified_split, tokenize)
from shared.environment_utils import data_dir, get_device, get_run_mode, print_environment, set_seed
from shared.evaluation_utils import (classification_metrics, count_parameters, get_confusion_matrix,
                                     print_classification_report, save_metrics)
from shared.visualization_utils import (PALETTE, color, plot_confusion_matrix, plot_curves, save_fig,
                                        set_style)

set_style()
SEED = 42
MODE = get_run_mode()
OUT = os.path.join(HERE, "outputs")
os.makedirs(OUT, exist_ok=True)
set_seed(SEED)
print_environment()
DEVICE = get_device()
CONFIGS = {
    "smoke": dict(train=4000, epochs=1, max_len=64, char_len=256, vocab=20000),
    "demo": dict(train=None, epochs=5, max_len=64, char_len=256, vocab=30000),   # None = all 114k training texts
    "full": dict(train=None, epochs=10, max_len=100, char_len=400, vocab=50000),
}
CFG = CONFIGS[MODE]
BATCH, LR, EMB = 128, 1e-3, 128
print("Configuration:", CFG, "| batch:", BATCH, "| lr:", LR, "| embedding dim:", EMB, "| seed:", SEED)
CLASSES = ["World", "Sports", "Business", "Sci/Tech"]

# %% [markdown]
# ## A. Dataset – AG News
# AG News (from the Hugging Face Hub repository `fancyzhx/ag_news`) contains news articles (title +
# description) from more than 2,000 sources in **four classes**:
# **World** (international news / politics), **Sports**, **Business** (markets, companies, economy) and
# **Sci/Tech** (science, technology, internet, space). There are 120,000 training and 7,600 test articles,
# exactly balanced across classes. We hold out a stratified 5% of the training split for validation.

# %% tags=["shot:program_04_dataset"]
from datasets import load_dataset

ag = load_dataset("fancyzhx/ag_news", cache_dir=os.path.join(data_dir(), "hf_cache"))
print(ag)
train_text_all = np.array(ag["train"]["text"], dtype=object)
train_y_all = np.array(ag["train"]["label"])
test_text = np.array(ag["test"]["text"], dtype=object)
test_y = np.array(ag["test"]["label"])

tr_idx, va_idx = stratified_split(train_y_all, frac=0.05, seed=SEED)
if CFG["train"]:
    tr_idx = np.random.default_rng(SEED).permutation(tr_idx)[:CFG["train"]]
train_text, train_y = train_text_all[tr_idx], train_y_all[tr_idx]
val_text, val_y = train_text_all[va_idx], train_y_all[va_idx]
print(f"train={len(train_y)}  val={len(val_y)}  test={len(test_y)}")
print("Class counts train:", np.bincount(train_y).tolist(), "| val:", np.bincount(val_y).tolist(),
      "| test:", np.bincount(test_y).tolist())
for c in range(4):
    print(f"[{CLASSES[c]}] {test_text[np.where(test_y == c)[0][0]][:120]}...")

# %% [markdown]
# ### Text cleaning, tokenisation, vocabulary and padding
# * **Cleaning:** lower-casing, removal of HTML tags and backslash escapes (AG News contains `\` artefacts),
#   whitespace normalisation.
# * **Tokenisation:** regular-expression word tokenizer (alphanumeric words, contractions kept).
# * **Vocabulary:** built from the **training split only** (no leakage); words with frequency ≥ 2, capped at
#   the configured size; index 0 = `<pad>`, 1 = `<unk>` (out-of-vocabulary).
# * **Padding:** post-padding / truncation to a fixed length; the true length of every sequence is stored so
#   that the models can ignore padded positions.
# * **Characters (for the extension):** the first *N* characters of the cleaned text mapped to a 70-symbol
#   alphabet (letters, digits, punctuation; 0 = pad, 1 = unknown character).

# %%
train_tok = [tokenize(t) for t in train_text]
val_tok = [tokenize(t) for t in val_text]
test_tok = [tokenize(t) for t in test_text]
vocab = build_vocab(train_tok, max_size=CFG["vocab"], min_freq=2)
lengths_all = np.array([len(t) for t in train_tok])
print(f"Vocabulary size: {len(vocab)}  | tokens per article: mean {lengths_all.mean():.1f}, "
      f"95th percentile {np.percentile(lengths_all, 95):.0f}, max {lengths_all.max()}")
oov = np.mean([w not in vocab for toks in test_tok for w in toks])
print(f"Test-set OOV rate: {oov*100:.2f}% | sequences longer than max_len={CFG['max_len']}: "
      f"{np.mean(lengths_all > CFG['max_len'])*100:.2f}% (truncated)")

ALPHABET = "abcdefghijklmnopqrstuvwxyz0123456789-,;.!?:'\"/|_@#$%^&*~`+=<>()[]{} "
CHAR_LUT = np.ones(256, dtype=np.uint8)                       # 1 = unknown char
for i, ch in enumerate(ALPHABET):
    CHAR_LUT[ord(ch)] = i + 2                                  # 0 = pad


def encode_chars(texts, n):
    out = np.zeros((len(texts), n), dtype=np.uint8)
    lens = np.zeros(len(texts), dtype=np.int64)
    for i, t in enumerate(texts):
        b = np.frombuffer(clean_text(t)[:n].encode("ascii", "replace"), dtype=np.uint8)
        out[i, :len(b)] = CHAR_LUT[b]
        lens[i] = max(len(b), 1)
    return out, lens


def make_split(tok, texts, y):
    ids, lens = pad_sequences([encode(t, vocab) for t in tok], CFG["max_len"])
    chars, clens = encode_chars(texts, CFG["char_len"])
    return {"ids": torch.tensor(ids, device=DEVICE), "len": torch.tensor(lens, device=DEVICE),
            "chars": torch.tensor(chars, device=DEVICE), "clen": torch.tensor(clens, device=DEVICE),
            "y": torch.tensor(y, device=DEVICE)}


DATA = {"train": make_split(train_tok, train_text, train_y), "val": make_split(val_tok, val_text, val_y),
        "test": make_split(test_tok, test_text, test_y)}
ex = DATA["train"]
print("Example text   :", train_text[0][:100])
print("Tokens         :", train_tok[0][:12])
print("Padded ids     :", ex["ids"][0][:16].tolist(), "... length =", ex["len"][0].item())
print("Character ids  :", ex["chars"][0][:20].tolist())
print({k: tuple(v["ids"].shape) for k, v in DATA.items()})

# %% tags=["shot:program_04_exploration"]
fig = plt.figure(figsize=(16, 8.2))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15])
ax1, ax2, ax3 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])
counts = [np.bincount(train_y, minlength=4), np.bincount(val_y, minlength=4), np.bincount(test_y, minlength=4)]
w = 0.27
for j, (name, cnt) in enumerate(zip(["train", "validation", "test"], counts)):
    ax1.bar(np.arange(4) + (j - 1) * w, cnt, width=w, label=name, color=color(j), edgecolor="white", linewidth=1)
ax1.set_xticks(range(4), CLASSES); ax1.set_ylabel("Number of articles"); ax1.set_yscale("log")
ax1.set_title("Class distribution per split (log scale)"); ax1.legend(); ax1.grid(axis="x", visible=False)
for c in range(4):
    ax2.hist(lengths_all[train_y == c], bins=np.arange(0, 120, 3), histtype="step", linewidth=2, color=color(c),
             label=CLASSES[c])
ax2.axvline(CFG["max_len"], color="#666666", linestyle="--", linewidth=1)
ax2.text(CFG["max_len"] + 1, ax2.get_ylim()[1] * 0.9, f"max_len = {CFG['max_len']}", color="#666666", fontsize=9)
ax2.set_xlabel("Tokens per article"); ax2.set_ylabel("Number of articles"); ax2.set_title("Article length by class")
ax2.legend()
ax3.axis("off")
cell_text = []
for c in range(4):
    for k in np.where(train_y == c)[0][:2]:
        t = train_text[k].replace("\\", " ")
        cell_text.append([CLASSES[c], (t[:120] + "...") if len(t) > 120 else t, len(train_tok[k])])
tb = ax3.table(cellText=cell_text, colLabels=["Label", "Text (first 120 characters)", "Tokens"],
               colWidths=[0.08, 0.84, 0.06], loc="center", cellLoc="left")
tb.auto_set_font_size(False); tb.set_fontsize(9); tb.scale(1, 1.55)
for (r, cidx), cell in tb.get_celld().items():
    cell.set_edgecolor("#e7e7e7")
    if r == 0:
        cell.set_text_props(weight="bold"); cell.set_facecolor("#f4f4f4")
ax3.set_title("Sample training records", pad=4)
fig.suptitle("Program 4A – AG News dataset exploration")
fig.tight_layout()
save_fig(fig, os.path.join(OUT, "dataset_samples.png"))

# %% [markdown]
# ## B–D. Models
#
# **B. Mean-pooled embedding baseline:** tokens → Embedding(128) → *masked* mean over the real tokens →
# Dense(4) → Softmax. Word order is ignored (bag-of-embeddings).
#
# **C. Multi-kernel 1D CNN:** tokens → Embedding(128) → four parallel Conv1D branches with kernel sizes
# **2, 3, 4, 5** (100 filters each, ReLU) → *masked* global max pooling → concatenation (400 features) →
# Dropout(0.5) → Dense(4) → Softmax. Each branch detects n-gram patterns of a different width.
#
# *Padding handling:* the convolutions use no padding, so branch *k* produces `L − k + 1` outputs and output
# position *t* covers tokens *t … t+k−1*. Positions whose window extends past the true length are set to −∞
# before the max-pool, so padded tokens never contribute (a text shorter than *k* keeps exactly one window).
#
# **D. Student-designed extension – character–word feature fusion.** The word branch is the multi-kernel CNN
# above. A parallel **character branch** embeds the first 256 characters (32-dim) and applies Conv1D with
# kernel sizes 3, 5, 7 (128 filters each, ReLU, masked global max pooling → 384 features). The two
# representations are concatenated (784 features) → Dropout(0.5) → Dense(4) → Softmax.
#
# *Justification.* Word models map any unseen or misspelled word to `<unk>` and lose its information.
# Character n-grams capture sub-word cues (prefixes/suffixes, names, numbers such as "q3", "2-1",
# tickers) and are robust to spelling errors, so they complement the word features. The classification head is
# identical to model C, so the ablation isolates the contribution of the character branch.

# %%
def masked_max(h, valid):
    """h: (B, C, T) conv outputs; valid: (B, T) bool. Max over valid positions only."""
    return h.masked_fill(~valid.unsqueeze(1), float("-inf")).max(dim=2).values


def valid_positions(lengths, T, k):
    """Output position t of a size-k convolution is valid if the window t..t+k-1 lies inside the text."""
    n_valid = (lengths - k + 1).clamp(min=1)
    return torch.arange(T - k + 1, device=lengths.device).unsqueeze(0) < n_valid.unsqueeze(1)


class MeanEmbedding(nn.Module):
    def __init__(self, vocab_size, emb=EMB, n_classes=4):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=0)
        self.fc = nn.Linear(emb, n_classes)

    def forward(self, b):
        e = self.emb(b["ids"])                                     # (B, T, E)
        mask = (torch.arange(e.shape[1], device=e.device)[None] < b["len"][:, None]).float()
        pooled = (e * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)   # mean over real tokens
        return self.fc(pooled)


class WordCNNBranch(nn.Module):
    def __init__(self, vocab_size, emb=EMB, kernels=(2, 3, 4, 5), filters=100):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(emb, filters, k) for k in kernels])
        self.kernels, self.out_dim = kernels, filters * len(kernels)

    def forward(self, ids, lengths):
        x = self.emb(ids).transpose(1, 2)                          # (B, E, T)
        feats = [masked_max(F.relu(conv(x)), valid_positions(lengths, x.shape[2], k))
                 for conv, k in zip(self.convs, self.kernels)]
        return torch.cat(feats, dim=1)


class CharCNNBranch(nn.Module):
    def __init__(self, n_chars=len(ALPHABET) + 2, emb=32, kernels=(3, 5, 7), filters=128):
        super().__init__()
        self.emb = nn.Embedding(n_chars, emb, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(emb, filters, k) for k in kernels])
        self.kernels, self.out_dim = kernels, filters * len(kernels)

    def forward(self, chars, lengths):
        x = self.emb(chars.long()).transpose(1, 2)
        return torch.cat([masked_max(F.relu(conv(x)), valid_positions(lengths, x.shape[2], k))
                          for conv, k in zip(self.convs, self.kernels)], dim=1)


class MultiKernelCNN(nn.Module):
    def __init__(self, vocab_size, n_classes=4):
        super().__init__()
        self.word = WordCNNBranch(vocab_size)
        self.drop = nn.Dropout(0.5)
        self.fc = nn.Linear(self.word.out_dim, n_classes)

    def forward(self, b):
        return self.fc(self.drop(self.word(b["ids"], b["len"])))


class CharCNNOnly(nn.Module):
    def __init__(self, n_classes=4):
        super().__init__()
        self.char = CharCNNBranch()
        self.drop = nn.Dropout(0.5)
        self.fc = nn.Linear(self.char.out_dim, n_classes)

    def forward(self, b):
        return self.fc(self.drop(self.char(b["chars"], b["clen"])))


class CharWordFusionCNN(nn.Module):
    def __init__(self, vocab_size, n_classes=4):
        super().__init__()
        self.word = WordCNNBranch(vocab_size)
        self.char = CharCNNBranch()
        self.drop = nn.Dropout(0.5)
        self.fc = nn.Linear(self.word.out_dim + self.char.out_dim, n_classes)

    def forward(self, b):
        fused = torch.cat([self.word(b["ids"], b["len"]), self.char(b["chars"], b["clen"])], dim=1)
        return self.fc(self.drop(fused))

# %% [markdown]
# **Sanity check of the padding mask.** The prediction of the CNN for a sentence must not change when extra
# padding is appended (we compare the same sentence padded to 64 and to 80 tokens).

# %% tags=["shot:program_04_model_summary"]
set_seed(SEED)
_m = MultiKernelCNN(len(vocab)).to(DEVICE).eval()
b1 = {k: v[:4] for k, v in DATA["val"].items()}
b2 = dict(b1, ids=F.pad(b1["ids"], (0, 16)))
with torch.no_grad():
    diff = (_m(b1) - _m(b2)).abs().max().item()
print(f"Max |logit difference| after adding 16 extra padding tokens: {diff:.2e} -> padding ignored: {diff < 1e-5}")

MODEL_BUILDERS = {
    "Mean-pooled embedding (baseline)": lambda: MeanEmbedding(len(vocab)),
    "Multi-kernel CNN": lambda: MultiKernelCNN(len(vocab)),
    "Multi-kernel CNN + char-word fusion": lambda: CharWordFusionCNN(len(vocab)),
    "Character CNN only (ablation)": lambda: CharCNNOnly(),
}
for name, build in MODEL_BUILDERS.items():
    set_seed(SEED)
    m_ = build()
    print(f"{name:38s} trainable parameters: {count_parameters(m_):>10,}")
print(CharWordFusionCNN(len(vocab)))

# %% tags=["shot:program_04_architecture"]
def draw_architecture(path):
    fig, ax = plt.subplots(figsize=(15, 6.6))
    ax.set_xlim(0, 15); ax.set_ylim(0, 7.2); ax.axis("off")

    def box(x, y, w, h, text, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc,
                                    ec="#191919", lw=1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9.5, color="#191919")

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12, color="#666666", lw=1.2))

    word_c, char_c, head_c = "#cce3fd", "#fde3cf", "#d5f5ec"
    box(0.2, 5.0, 1.9, 1.0, f"Word ids\n(B x {CFG['max_len']})", word_c)
    box(2.6, 5.0, 2.0, 1.0, f"Word embedding\n{len(vocab):,} x {EMB}", word_c)
    for i, k in enumerate((2, 3, 4, 5)):
        box(5.2, 6.35 - i * 0.62, 2.4, 0.5, f"Conv1D k={k}, 100 + ReLU", word_c)
        arrow(4.6, 5.5, 5.2, 6.6 - i * 0.62)
        arrow(7.6, 6.6 - i * 0.62, 8.2, 5.5)
    box(8.2, 5.0, 2.0, 1.0, "Masked global\nmax pool -> 400", word_c)
    box(0.2, 1.2, 1.9, 1.0, f"Char ids\n(B x {CFG['char_len']})", char_c)
    box(2.6, 1.2, 2.0, 1.0, f"Char embedding\n{len(ALPHABET)+2} x 32", char_c)
    for i, k in enumerate((3, 5, 7)):
        box(5.2, 2.25 - i * 0.62, 2.4, 0.5, f"Conv1D k={k}, 128 + ReLU", char_c)
        arrow(4.6, 1.7, 5.2, 2.5 - i * 0.62)
        arrow(7.6, 2.5 - i * 0.62, 8.2, 1.7)
    box(8.2, 1.2, 2.0, 1.0, "Masked global\nmax pool -> 384", char_c)
    box(10.8, 3.1, 1.6, 1.0, "Concatenate\n784", head_c)
    box(12.8, 3.1, 1.0, 1.0, "Dropout\n0.5", head_c)
    box(13.95, 2.0, 0.95, 3.2, "Dense 4\n+\nSoftmax", head_c)
    for (x1, y1, x2, y2) in [(2.1, 5.5, 2.6, 5.5), (2.1, 1.7, 2.6, 1.7), (10.2, 5.5, 10.8, 3.9), (10.2, 1.7, 10.8, 3.3),
                             (12.4, 3.6, 12.8, 3.6), (13.8, 3.6, 13.95, 3.6)]:
        arrow(x1, y1, x2, y2)
    ax.text(0.2, 6.6, "Word branch = Model C (multi-kernel CNN)", fontsize=10.5, weight="bold", color="#1757ac")
    ax.text(0.2, 2.75, "Character branch (student extension)", fontsize=10.5, weight="bold", color="#b24d12")
    ax.set_title("Program 4 – Character–word fusion multi-kernel CNN (removing the character branch gives Model C)")
    save_fig(fig, path)


draw_architecture(os.path.join(OUT, "model_architecture.png"))

# %% [markdown]
# ## Training (identical for every model)
# Adam (lr 0.001), batch 128, cross-entropy loss, same seed and same data splits for every model. After each
# epoch the validation set is evaluated; the weights of the best validation epoch are restored before testing.
# The test set is used once per model, after training.

# %%
def batches(d, idx, size=BATCH):
    for i in range(0, len(idx), size):
        j = idx[i:i + size]
        yield {k: v[j] for k, v in d.items()}


@torch.no_grad()
def predict(model, d, size=1024):
    model.eval()
    idx = torch.arange(len(d["y"]), device=DEVICE)
    return torch.cat([model(b) for b in batches(d, idx, size)])


def fit(name, model):
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    hist = {k: [] for k in ["train_loss", "train_acc", "val_loss", "val_acc"]}
    best = (-1, None, 0)
    d = DATA["train"]
    t0 = time.perf_counter()
    for ep in range(1, CFG["epochs"] + 1):
        model.train()
        perm = torch.randperm(len(d["y"]), device=DEVICE)
        tl, tc = 0.0, 0
        for b in batches(d, perm):
            out = model(b)
            loss = F.cross_entropy(out, b["y"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tl += loss.item() * len(b["y"]); tc += (out.argmax(1) == b["y"]).sum().item()
        vlog = predict(model, DATA["val"])
        vl = F.cross_entropy(vlog, DATA["val"]["y"]).item()
        va = (vlog.argmax(1) == DATA["val"]["y"]).float().mean().item()
        for k, v in zip(hist, [tl / len(d["y"]), tc / len(d["y"]), vl, va]):
            hist[k].append(v)
        if va > best[0]:
            best = (va, {k: v.detach().clone() for k, v in model.state_dict().items()}, ep)
        print(f"  [{name}] epoch {ep}/{CFG['epochs']} train_loss={hist['train_loss'][-1]:.4f} "
              f"train_acc={hist['train_acc'][-1]:.4f} val_loss={vl:.4f} val_acc={va:.4f}")
    hist["time"] = time.perf_counter() - t0
    model.load_state_dict(best[1])
    hist["best_epoch"], hist["best_val_acc"] = best[2], best[0]
    return hist

# %% tags=["shot:program_04_cnn_training"]
RESULTS, HISTS, PREDS, MODELS = [], {}, {}, {}
for name, build in MODEL_BUILDERS.items():
    set_seed(SEED)
    model = build().to(DEVICE)
    print(f"\n=== {name} ({count_parameters(model):,} parameters) ===")
    h = fit(name, model)
    t1 = time.perf_counter()
    logits = predict(model, DATA["test"])
    torch.cuda.synchronize() if DEVICE.type == "cuda" else None
    infer = time.perf_counter() - t1
    y_pred = logits.argmax(1).cpu().numpy()
    mtr = classification_metrics(test_y, y_pred)
    HISTS[name], PREDS[name], MODELS[name] = h, y_pred, model
    RESULTS.append({"model": name, **{f"test_{k}": v for k, v in mtr.items()}, "params": count_parameters(model),
                    "train_time_s": h["time"], "inference_ms_per_1k": infer * 1000 / len(test_y) * 1000,
                    "best_epoch": h["best_epoch"], "best_val_acc": h["best_val_acc"], "epochs": CFG["epochs"],
                    "batch_size": BATCH, "lr": LR, "max_len": CFG["max_len"], "char_len": CFG["char_len"],
                    "vocab_size": len(vocab), "train_size": len(train_y), "seed": SEED, "run_mode": MODE})
    print(f"  TEST accuracy={mtr['accuracy']:.4f} macroF1={mtr['f1_macro']:.4f} weightedF1={mtr['f1_weighted']:.4f} "
          f"train_time={h['time']:.1f}s")

# %% [markdown]
# ## E. Ablation study
# Same splits, same training procedure, same evaluation. Rows: (1) baseline, (2) multi-kernel CNN,
# (3) CNN + extension, plus (4) the character branch alone to show what the extension learns by itself.

# %% tags=["shot:program_04_ablation"]
res_df = pd.DataFrame(RESULTS)
show_cols = ["model", "test_accuracy", "test_precision_macro", "test_recall_macro", "test_f1_macro",
             "test_f1_weighted", "params", "train_time_s"]
with pd.option_context("display.width", 220):
    print(res_df[show_cols].round(4).to_string(index=False))
best_name = res_df.sort_values("best_val_acc", ascending=False).iloc[0]["model"]
print(f"\nModel selected by validation accuracy: {best_name}")
print("\nClassification report (" + best_name + "):")
report = print_classification_report(test_y, PREDS[best_name], CLASSES)
with open(os.path.join(OUT, "classification_report.txt"), "w") as f:
    f.write(f"Model: {best_name}\n\n{report}")

# %% [markdown]
# ### Robustness to spelling errors
# To test the motivation of the extension, we corrupt the **test** texts with synthetic typos: each word of
# 4+ letters is, with probability 0.15, altered by one random character deletion, insertion, substitution or
# swap of adjacent characters (fixed seed). The models are *not* retrained.

# %% tags=["shot:program_04_robustness"]
def add_typos(text, p, rng):
    words = text.split(" ")
    letters = "abcdefghijklmnopqrstuvwxyz"
    for i, wd in enumerate(words):
        if len(wd) >= 4 and wd.isalpha() and rng.random() < p:
            j = rng.integers(1, len(wd) - 1)
            op = rng.integers(4)
            if op == 0:
                wd = wd[:j] + wd[j + 1:]
            elif op == 1:
                wd = wd[:j] + letters[rng.integers(26)] + wd[j:]
            elif op == 2:
                wd = wd[:j] + letters[rng.integers(26)] + wd[j + 1:]
            else:
                wd = wd[:j - 1] + wd[j] + wd[j - 1] + wd[j + 1:]
            words[i] = wd
    return " ".join(words)


rng_t = np.random.default_rng(SEED)
noisy_text = np.array([add_typos(t, 0.15, rng_t) for t in test_text], dtype=object)
print("Original :", test_text[1][:110]); print("With typos:", noisy_text[1][:110])
noisy_tok = [tokenize(t) for t in noisy_text]
print(f"OOV rate clean test {oov*100:.2f}% -> noisy test "
      f"{np.mean([w not in vocab for toks in noisy_tok for w in toks])*100:.2f}%")
NOISY = make_split(noisy_tok, noisy_text, test_y)
for r in RESULTS:
    yp = predict(MODELS[r["model"]], NOISY).argmax(1).cpu().numpy()
    r["noisy_test_accuracy"] = classification_metrics(test_y, yp)["accuracy"]
    r["accuracy_drop_with_typos"] = r["test_accuracy"] - r["noisy_test_accuracy"]
    print(f"{r['model']:38s} clean={r['test_accuracy']:.4f} typos={r['noisy_test_accuracy']:.4f} "
          f"drop={r['accuracy_drop_with_typos']*100:.2f} points")
res_df = pd.DataFrame(RESULTS)

# %% tags=["shot:program_04_results"]
names = list(MODEL_BUILDERS)
short = ["Mean-emb\nbaseline", "Multi-kernel\nCNN", "CNN + char-word\nfusion", "Char CNN\nonly"]
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
for ax, key, title in [(axes[0], "train_acc", "Training accuracy"), (axes[1], "val_acc", "Validation accuracy")]:
    plot_curves(ax, {s.replace("\n", " "): HISTS[n][key] for s, n in zip(short, names)}, "Epoch", "Accuracy", title)
fig.suptitle("Program 4 – Training and validation accuracy (AG News)")
fig.tight_layout()
save_fig(fig, os.path.join(OUT, "training_accuracy.png"))
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
for ax, key, title in [(axes[0], "train_loss", "Training loss"), (axes[1], "val_loss", "Validation loss")]:
    plot_curves(ax, {s.replace("\n", " "): HISTS[n][key] for s, n in zip(short, names)}, "Epoch",
                "Cross-entropy loss", title)
fig.suptitle("Program 4 – Training and validation loss (AG News)")
fig.tight_layout()
save_fig(fig, os.path.join(OUT, "training_loss.png"))

plot_confusion_matrix(get_confusion_matrix(test_y, PREDS[best_name], 4), CLASSES,
                      f"Program 4 – Confusion matrix: {best_name}", os.path.join(OUT, "confusion_matrix.png"),
                      figsize=(6.8, 5.6))

fig, axes = plt.subplots(1, 3, figsize=(18, 4.8))
metrics_plot = ["test_accuracy", "test_f1_macro", "noisy_test_accuracy"]
labels_plot = ["Accuracy (clean test)", "Macro F1 (clean test)", "Accuracy (test with typos)"]
x = np.arange(len(names)); w = 0.26
for j, (mk, lab) in enumerate(zip(metrics_plot, labels_plot)):
    bars = axes[0].bar(x + (j - 1) * w, res_df[mk], width=w, label=lab, color=color(j), edgecolor="white", linewidth=1)
    for b, v in zip(bars, res_df[mk]):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.002, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5,
                     rotation=90)
axes[0].set_xticks(x, short, fontsize=9); axes[0].set_ylim(res_df[metrics_plot].values.min() - 0.03, 1.0)
axes[0].set_ylabel("Score"); axes[0].set_title("Test metrics"); axes[0].legend(loc="lower left", fontsize=8.5)
axes[0].grid(axis="x", visible=False)
axes[1].bar(x, res_df["params"] / 1e6, color=PALETTE[0], width=0.55)
for i, v in enumerate(res_df["params"] / 1e6):
    axes[1].text(i, v, f"{v:.2f}M", ha="center", va="bottom", fontsize=9)
axes[1].set_xticks(x, short, fontsize=9); axes[1].set_ylabel("Trainable parameters (millions)")
axes[1].set_title("Model size"); axes[1].grid(axis="x", visible=False)
axes[2].bar(x, res_df["train_time_s"], color=PALETTE[0], width=0.55)
for i, v in enumerate(res_df["train_time_s"]):
    axes[2].text(i, v, f"{v:.0f}s", ha="center", va="bottom", fontsize=9)
axes[2].set_xticks(x, short, fontsize=9); axes[2].set_ylabel(f"Training time for {CFG['epochs']} epochs (s)")
axes[2].set_title("Training time"); axes[2].grid(axis="x", visible=False)
fig.suptitle("Program 4E – Ablation study: baseline vs multi-kernel CNN vs character–word fusion")
fig.tight_layout()
save_fig(fig, os.path.join(OUT, "ablation_comparison.png"))

# %% tags=["shot:program_04_final_metrics"]
metrics_df = save_metrics(RESULTS, os.path.join(OUT, "metrics.csv"), show=False)
with pd.option_context("display.width", 220):
    print(metrics_df[["model", "test_accuracy", "test_f1_macro", "test_f1_weighted", "noisy_test_accuracy",
                      "accuracy_drop_with_typos", "params", "train_time_s"]].round(4).to_string(index=False))
base, cnn_r, fus = (metrics_df.set_index("model").loc[n] for n in names[:3])
print(f"\nCNN vs baseline: {(cnn_r.test_accuracy - base.test_accuracy)*100:+.2f} accuracy points")
print(f"Extension vs CNN: {(fus.test_accuracy - cnn_r.test_accuracy)*100:+.2f} accuracy points on clean test, "
      f"{(fus.noisy_test_accuracy - cnn_r.noisy_test_accuracy)*100:+.2f} points on the typo test")

# %% [markdown]
# ## Conclusion
# The measured results above (also in `outputs/metrics.csv`) compare the bag-of-embeddings baseline, the
# multi-kernel 1D CNN and the character–word fusion extension under identical splits and training settings.
# The ablation isolates the effect of (i) n-gram convolution over word embeddings and (ii) adding the
# character branch, both on clean test data and on test data with injected spelling errors. The
# interpretation of the observed differences is written in this program's README.
