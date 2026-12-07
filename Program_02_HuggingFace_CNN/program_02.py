# %% [markdown]
# # Program 2 – Hugging Face, NumPy Convolution, Max Pooling and CNN
#
# **Student:** Tejas Alai  |  **USN:** 1BM25AI442  |  **Branch:** AIML, Third Year B.E.
# **College:** BMS College of Engineering, Bengaluru  |  **Subject:** Deep Learning – Self-Learning Component (CE)
#
# **Objective.** Introduce the Hugging Face Hub, dataset loading and model cards. Implement convolution
# and max-pooling using NumPy only. Explore kernel size, stride and padding, and build a basic CNN for
# CIFAR-10 classification.
#
# Run mode is selected with `DL_RUN_MODE` = `smoke` | `demo` (default) | `full`.

# %% tags=["shot:program_02_execution"]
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
    "smoke": dict(train=2000, val=500, test=1000, epochs=1),
    "demo": dict(train=45000, val=5000, test=10000, epochs=25),
    "full": dict(train=45000, val=5000, test=10000, epochs=60),
}
CFG = CONFIGS[MODE]
BATCH, LR = 128, 1e-3
print("Configuration:", CFG, "| batch:", BATCH, "| lr:", LR, "| seed:", SEED)
METRICS = []

# %% [markdown]
# ## Part A – The Hugging Face Hub
#
# **Hugging Face** is an open platform for machine-learning artefacts. Its **Hub** (huggingface.co) hosts
# git-based repositories of three kinds:
#
# * **Model repositories** – weights, configuration, tokenizer files and a `README.md` *model card*.
# * **Dataset repositories** – data files (often Parquet) plus a *dataset card* describing the data.
# * **Spaces** – hosted demo applications.
#
# The `datasets` library downloads a dataset repository once, caches it locally (Apache Arrow format,
# memory-mapped) and exposes it as a `DatasetDict` of splits. `huggingface_hub` lets us query repository
# metadata and read model cards without downloading model weights. No authentication is needed for
# public repositories, and nothing is uploaded in this program.
#
# ### A.1 Loading and inspecting a small public dataset (Rotten Tomatoes movie reviews)

# %% tags=["shot:program_02_huggingface"]
from datasets import load_dataset
from huggingface_hub import HfApi, ModelCard

HF_CACHE = os.path.join(data_dir(), "hf_cache")
api = HfApi()
rt_info = api.dataset_info("cornell-movie-review-data/rotten_tomatoes")
print("Dataset repo id :", rt_info.id)
print("Last modified   :", rt_info.last_modified)
print("Tags (first 8)  :", rt_info.tags[:8])
print("Repository files:", [s.rfilename for s in rt_info.siblings][:8])

rt = load_dataset("cornell-movie-review-data/rotten_tomatoes", cache_dir=HF_CACHE)
print(rt)
print("Features:", rt["train"].features)
label_names = rt["train"].features["label"].names
for ex in rt["train"].shuffle(seed=SEED).select(range(3)):
    print(f"  [{label_names[ex['label']]}] {ex['text'][:110]}...")

# %% [markdown]
# ### A.2 Dataset preprocessing with `map` and `filter`
# `Dataset.map` applies a function to every example (batched for speed) and adds new columns;
# `Dataset.filter` keeps rows that satisfy a condition. Both are cached and never modify the original files.

# %%
def add_length(batch):
    return {"n_words": [len(t.split()) for t in batch["text"]]}


rt_proc = rt.map(add_length, batched=True)
rt_short = rt_proc["train"].filter(lambda ex: ex["n_words"] <= 15)
df_rt = rt_proc["train"].to_pandas()
print(f"Train reviews: {len(df_rt)}, label balance: {df_rt.label.value_counts().to_dict()}")
print(f"Words per review: mean {df_rt.n_words.mean():.1f}, median {df_rt.n_words.median():.0f}, max {df_rt.n_words.max()}")
print(f"Reviews with <= 15 words after filter(): {len(rt_short)}")

fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
axes[0].hist(df_rt.n_words, bins=40, color=PALETTE[0], edgecolor="white")
axes[0].set_xlabel("Words per review"); axes[0].set_ylabel("Number of reviews")
axes[0].set_title("Review length distribution (train split)")
counts = df_rt.label.value_counts().sort_index()
axes[1].bar([label_names[i] for i in counts.index], counts.values, color=PALETTE[0], width=0.5)
axes[1].set_ylabel("Number of reviews"); axes[1].set_title("Label distribution (train split)")
axes[1].grid(axis="x", visible=False)
fig.suptitle("Program 2A – Hugging Face dataset inspection: rotten_tomatoes")
fig.tight_layout()
save_fig(fig, os.path.join(OUT, "huggingface_dataset_inspection.png"))

# %% [markdown]
# ### A.3 Model cards
# A **model card** is the `README.md` of a model repository. It starts with YAML metadata (license,
# language, datasets, tags) followed by sections describing the model, intended uses, training data,
# evaluation and limitations. Below we read the metadata and section headings of a public model card.

# %% tags=["shot:program_02_model_card"]
card = ModelCard.load("distilbert/distilbert-base-uncased")
meta = card.data.to_dict()
print("Model card metadata:")
for k in ["license", "language", "datasets", "tags"]:
    print(f"  {k}: {meta.get(k)}")
headings = [l.strip() for l in card.text.splitlines() if l.startswith("#")]
print("Section headings:", headings[:14])
m_info = api.model_info("distilbert/distilbert-base-uncased")
print("Pipeline tag:", m_info.pipeline_tag, "| library:", m_info.library_name)

# %% [markdown]
# The model card for **our own CIFAR-10 CNN** (`MODEL_CARD.md` in this folder) is generated at the end
# of this program from the measured test metrics, following the same structure.
#
# ### A.4 Loading CIFAR-10 from the Hugging Face Hub
# CIFAR-10 (60,000 colour images 32×32, 10 classes, 50k train / 10k test) is loaded from the dataset
# repository `uoft-cs/cifar10`. The decoded arrays are cached as a compressed `.npz` file for fast reloads.

# %% tags=["shot:program_02_dataset"]
cifar_cache = os.path.join(data_dir(), "cifar10_uint8.npz")
if os.path.exists(cifar_cache):
    z = np.load(cifar_cache)
    Xtrain_all, ytrain_all, Xtest_all, ytest_all = z["xtr"], z["ytr"], z["xte"], z["yte"]
    CIFAR_CLASSES = list(z["classes"])
else:
    cifar = load_dataset("uoft-cs/cifar10", cache_dir=HF_CACHE)
    print(cifar)
    CIFAR_CLASSES = cifar["train"].features["label"].names
    t0 = time.time()
    to_np = lambda split: (np.stack([np.asarray(im) for im in cifar[split]["img"]]), np.array(cifar[split]["label"]))
    Xtrain_all, ytrain_all = to_np("train")
    Xtest_all, ytest_all = to_np("test")
    np.savez_compressed(cifar_cache, xtr=Xtrain_all, ytr=ytrain_all, xte=Xtest_all, yte=ytest_all,
                        classes=np.array(CIFAR_CLASSES))
    print(f"decoded images in {time.time()-t0:.1f}s")
CIFAR_CLASSES = [str(c) for c in CIFAR_CLASSES]
print("Train:", Xtrain_all.shape, Xtrain_all.dtype, "Test:", Xtest_all.shape, "Classes:", CIFAR_CLASSES)

# %% [markdown]
# ## Part B – 2D convolution from scratch (NumPy only)
#
# A convolution layer slides a small **kernel** $K$ ($k_h\times k_w$) over the input $X$. At each position
# the overlapping input patch is multiplied **element-wise** with the kernel and the products are **summed**
# to give one value of the output **feature map**:
#
# $$Y[i,j] = \sum_{m=0}^{k_h-1}\sum_{n=0}^{k_w-1} X[i\cdot s+m,\; j\cdot s+n]\; K[m,n]$$
#
# where $s$ is the stride. (Deep-learning libraries actually compute this *cross-correlation*; a
# mathematical convolution would flip the kernel first – for learned kernels the difference does not matter.)
# Only NumPy array indexing, multiplication and summation are used below – no library convolution function.

# %%
def pad2d(x, pad):
    """Zero-pad a 2D array. `pad` = (top, bottom, left, right)."""
    t, b, l, r = pad
    out = np.zeros((x.shape[0] + t + b, x.shape[1] + l + r), dtype=float)
    out[t:t + x.shape[0], l:l + x.shape[1]] = x
    return out


def same_padding(n, k, s):
    """'Same'-style padding (TensorFlow convention): output size = ceil(n / s)."""
    total = max((int(np.ceil(n / s)) - 1) * s + k - n, 0)
    return total // 2, total - total // 2


def conv2d_numpy(x, kernel, stride=1, padding="valid"):
    """Single-channel 2D convolution (cross-correlation) with explicit loops."""
    kh, kw = kernel.shape
    if padding == "same":
        (pt, pb), (pl, pr) = same_padding(x.shape[0], kh, stride), same_padding(x.shape[1], kw, stride)
        x = pad2d(x, (pt, pb, pl, pr))
    elif isinstance(padding, int) and padding > 0:
        x = pad2d(x, (padding,) * 4)
    H, W = x.shape
    oh, ow = (H - kh) // stride + 1, (W - kw) // stride + 1
    out = np.zeros((oh, ow))
    for i in range(oh):
        for j in range(ow):
            patch = x[i * stride:i * stride + kh, j * stride:j * stride + kw]
            out[i, j] = np.sum(patch * kernel)      # element-wise multiply, then sum
    return out


def output_size(n, k, s, p):
    return (n + 2 * p - k) // s + 1


# Step-by-step example on a 5x5 input with a 3x3 kernel
X_demo = np.arange(1, 26, dtype=float).reshape(5, 5)
K_demo = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]], dtype=float)  # vertical-edge kernel
print("Input X (5x5):\n", X_demo.astype(int))
print("Kernel K (3x3):\n", K_demo.astype(int))
for (i, j) in [(0, 0), (0, 1), (2, 2)]:
    patch = X_demo[i:i + 3, j:j + 3]
    prod = patch * K_demo
    print(f"\nOutput position ({i},{j}): patch =\n{patch.astype(int)}\n element-wise product =\n{prod.astype(int)}"
          f"\n sum = {prod.sum():.0f}")
Y_demo = conv2d_numpy(X_demo, K_demo)
print("\nFull output feature map (valid, stride 1) -> shape", Y_demo.shape, "\n", Y_demo)

# Independent check with a vectorised NumPy formulation (sliding windows + einsum)
from numpy.lib.stride_tricks import sliding_window_view
ref = np.einsum("ijkl,kl->ij", sliding_window_view(X_demo, (3, 3)), K_demo)
print("Matches vectorised NumPy reference:", np.allclose(ref, Y_demo))

# %% [markdown]
# ## Part C – Kernel size, stride and padding
#
# Output size along one dimension: $\;o = \left\lfloor \dfrac{n + 2p - k}{s} \right\rfloor + 1$
# for input size $n$, kernel $k$, padding $p$ and stride $s$.
# *Valid* padding uses $p=0$ (the output shrinks); *same* padding adds zeros so that $o=\lceil n/s\rceil$.
# We apply 3×3 and 5×5 kernels to a synthetic 64×64 image (clear edges) and to a CIFAR-10 test image.

# %% tags=["shot:program_02_convolution"]
def synthetic_image(n=64):
    img = np.zeros((n, n))
    img[10:30, 10:30] = 1.0                                     # square
    yy, xx = np.mgrid[:n, :n]
    img[(yy - 44) ** 2 + (xx - 42) ** 2 < 12 ** 2] = 0.6        # disc
    img[48:52, 4:30] = 0.9                                      # bar
    return img


KERNELS = {
    "3x3 Sobel-x (vertical edges)": np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], float),
    "3x3 Sharpen": np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], float),
    "5x5 Gaussian blur": np.outer([1, 4, 6, 4, 1], [1, 4, 6, 4, 1]) / 256.0,
    "5x5 Laplacian of Gaussian": np.array([[0, 0, -1, 0, 0], [0, -1, -2, -1, 0], [-1, -2, 16, -2, -1],
                                           [0, -1, -2, -1, 0], [0, 0, -1, 0, 0]], float),
}
img = synthetic_image()
cifar_img = Xtest_all[np.where(ytest_all == CIFAR_CLASSES.index("ship"))[0][0]]
cifar_gray = cifar_img.mean(axis=2) / 255.0

rows = []
fig, axes = plt.subplots(2, 5, figsize=(17, 7.2))
axes[0, 0].imshow(img, cmap="gray"); axes[0, 0].set_title(f"Input image {img.shape}")
axes[1, 0].imshow(cifar_gray, cmap="gray"); axes[1, 0].set_title(f"CIFAR-10 'ship' (gray) {cifar_gray.shape}")
for c, (kname, k) in enumerate(KERNELS.items(), start=1):
    for r, (im, pad) in enumerate([(img, "valid"), (cifar_gray, "same")]):
        out = conv2d_numpy(im, k, stride=1, padding=pad)
        axes[r, c].imshow(out, cmap="gray"); axes[r, c].set_title(f"{kname}\n{pad}, stride 1 -> {out.shape}", fontsize=9.5)
for ax in axes.ravel():
    ax.axis("off")
fig.suptitle("Program 2C – NumPy convolution with different kernels (row 1: valid padding, row 2: same padding)")
fig.tight_layout()
save_fig(fig, os.path.join(OUT, "convolution_output.png"))

# Systematic sweep: kernel size x stride x padding (output shape vs formula)
fig, axes = plt.subplots(2, 4, figsize=(16, 7.6))
k3, k5 = KERNELS["3x3 Sobel-x (vertical edges)"], KERNELS["5x5 Laplacian of Gaussian"]
configs = [(k3, "3x3", 1, "valid"), (k3, "3x3", 2, "valid"), (k3, "3x3", 1, "same"), (k3, "3x3", 2, "same"),
           (k5, "5x5", 1, "valid"), (k5, "5x5", 3, "valid"), (k5, "5x5", 1, "same"), (k5, "5x5", 3, "same")]
for ax, (k, kn, s, pad) in zip(axes.ravel(), configs):
    out = conv2d_numpy(img, k, stride=s, padding=pad)
    kk = k.shape[0]
    p_formula = 0 if pad == "valid" else sum(same_padding(64, kk, s)) / 2
    expected = (64 - kk) // s + 1 if pad == "valid" else int(np.ceil(64 / s))
    rows.append({"kernel": kn, "stride": s, "padding": pad, "input": "64x64", "total_pad_per_dim":
                 0 if pad == "valid" else sum(same_padding(64, kk, s)), "output_shape": f"{out.shape[0]}x{out.shape[1]}",
                 "formula_output": expected, "formula_matches": out.shape[0] == expected})
    ax.imshow(out, cmap="gray"); ax.axis("off")
    ax.set_title(f"{kn}, stride {s}, {pad}\noutput {out.shape[0]}x{out.shape[1]}", fontsize=10)
fig.suptitle("Program 2C – Effect of kernel size, stride and padding on the output feature map (64x64 input)")
fig.tight_layout()
save_fig(fig, os.path.join(OUT, "kernel_stride_padding.png"))
dims = pd.DataFrame(rows)
print(dims.to_string(index=False))
assert dims.formula_matches.all()

# %% [markdown]
# **Observation.** Larger kernels aggregate a wider neighbourhood (5×5 Gaussian blurs more strongly than a
# 3×3 kernel could) and shrink the output more under valid padding (64→60 instead of 64→62). Stride *s*
# down-samples the output by roughly a factor *s*. Same padding keeps the spatial size at ⌈n/s⌉, which keeps
# information at the image borders and makes it easier to stack many layers.
#
# ## Part D – Max pooling from scratch (NumPy only)
# Max pooling slides a window over each feature map and keeps only the **maximum** value in each window.
# It reduces spatial size, adds small translation invariance and has no learnable parameters.

# %% tags=["shot:program_02_max_pooling"]
def maxpool2d_numpy(x, size=2, stride=2):
    H, W = x.shape
    oh, ow = (H - size) // stride + 1, (W - size) // stride + 1
    out = np.zeros((oh, ow))
    for i in range(oh):
        for j in range(ow):
            out[i, j] = np.max(x[i * stride:i * stride + size, j * stride:j * stride + size])
    return out


fm_demo = np.array([[1, 3, 2, 1], [4, 6, 5, 0], [3, 1, 9, 2], [0, 2, 4, 8]], float)
print("Input feature map (4x4):\n", fm_demo.astype(int))
print("2x2 max pool, stride 2 ->\n", maxpool2d_numpy(fm_demo, 2, 2).astype(int))
print("2x2 max pool, stride 1 ->\n", maxpool2d_numpy(fm_demo, 2, 1).astype(int))
ref_pool = sliding_window_view(fm_demo, (2, 2))[::2, ::2].max(axis=(2, 3))
print("Matches vectorised NumPy reference:", np.allclose(ref_pool, maxpool2d_numpy(fm_demo, 2, 2)))

feature = np.maximum(conv2d_numpy(img, k3, 1, "same"), 0)   # ReLU(Sobel response) as input feature map
pools = [(2, 2), (2, 1), (3, 2), (4, 4)]
fig, axes = plt.subplots(1, len(pools) + 1, figsize=(17, 3.9))
axes[0].imshow(feature, cmap="magma"); axes[0].set_title(f"Feature map (ReLU of Sobel-x)\n{feature.shape}")
for ax, (sz, st) in zip(axes[1:], pools):
    p = maxpool2d_numpy(feature, sz, st)
    ax.imshow(p, cmap="magma"); ax.set_title(f"{sz}x{sz} max pool, stride {st}\noutput {p.shape}")
for ax in axes:
    ax.axis("off")
fig.suptitle("Program 2D – NumPy max pooling with different window sizes and strides")
fig.tight_layout()
save_fig(fig, os.path.join(OUT, "max_pooling_output.png"))

# %% [markdown]
# ## Part E – CNN for CIFAR-10 classification (PyTorch)
#
# **Data.** A stratified validation set of 5,000 images is held out from the 50,000 training images;
# the official 10,000 test images are used only for the final evaluation. Pixels are scaled to [0,1] and
# normalised per channel with the training-set mean and standard deviation. Training uses light data
# augmentation (random ±4 px translation and horizontal flips).
#
# **Architecture.** Input 3×32×32 → [Conv3×3(32)–ReLU–Conv3×3(32)–ReLU–MaxPool2] →
# [Conv3×3(64)–ReLU–Conv3×3(64)–ReLU–MaxPool2] → [Conv3×3(128)–ReLU–MaxPool2] → Flatten(2048) →
# Dense(256)–ReLU–Dropout(0.5) → Dense(10) → Softmax.
#
# **Training.** Adam (lr = 0.001) with cosine learning-rate decay, batch 128, cross-entropy loss
# (which applies softmax internally); the weights from the epoch with the best validation accuracy are kept.

# %%
from shared.data_utils import stratified_split

tr_idx, va_idx = stratified_split(ytrain_all, frac=0.1, seed=SEED)
rng = np.random.default_rng(SEED)
tr_idx = rng.permutation(tr_idx)[:CFG["train"]]
va_idx = rng.permutation(va_idx)[:CFG["val"]]
te_idx = np.arange(len(ytest_all))[:CFG["test"]]
mean = Xtrain_all[tr_idx].reshape(-1, 3).mean(0) / 255.0
std = Xtrain_all[tr_idx].reshape(-1, 3).std(0) / 255.0
print("Channel mean:", mean.round(4), "std:", std.round(4))


def to_t(X, y):
    x = (X.astype(np.float32) / 255.0 - mean) / std
    return (torch.tensor(x.transpose(0, 3, 1, 2), dtype=torch.float32, device=DEVICE),
            torch.tensor(y, dtype=torch.long, device=DEVICE))


D = {"train": to_t(Xtrain_all[tr_idx], ytrain_all[tr_idx]), "val": to_t(Xtrain_all[va_idx], ytrain_all[va_idx]),
     "test": to_t(Xtest_all[te_idx], ytest_all[te_idx])}
print({k: tuple(v[0].shape) for k, v in D.items()})


class CifarCNN(nn.Module):
    def __init__(self, n_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(128 * 4 * 4, 256), nn.ReLU(), nn.Dropout(0.5),
                                        nn.Linear(256, n_classes))

    def forward(self, x):
        return self.classifier(self.features(x))  # logits; softmax applied in loss / prediction


def model_summary(model, input_shape):
    rows, hooks = [], []
    for name, m in model.named_modules():
        if len(list(m.children())) == 0:
            hooks.append(m.register_forward_hook(lambda mod, i, o, name=name: rows.append(
                (name, mod.__class__.__name__, tuple(o.shape[1:]), sum(p.numel() for p in mod.parameters())))))
    with torch.no_grad():
        model(torch.zeros(1, *input_shape, device=DEVICE))
    for h in hooks:
        h.remove()
    df = pd.DataFrame(rows, columns=["layer", "type", "output_shape", "params"])
    print(df.to_string(index=False))
    print(f"Total trainable parameters: {count_parameters(model):,}")
    return df

# %% tags=["shot:program_02_model_summary"]
set_seed(SEED)
cnn = CifarCNN().to(DEVICE)
summary_df = model_summary(cnn, (3, 32, 32))

# %%
def augment(x, max_shift=4):
    n = x.shape[0]
    theta = torch.zeros(n, 2, 3, device=x.device)
    theta[:, 0, 0] = torch.where(torch.rand(n, device=x.device) < 0.5, -1.0, 1.0)
    theta[:, 1, 1] = 1.0
    theta[:, :, 2] = torch.randint(-max_shift, max_shift + 1, (n, 2), device=x.device).float() * 2 / 32
    return F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), padding_mode="zeros",
                         align_corners=False)


@torch.no_grad()
def predict(model, X, batch=1000):
    model.eval()
    return torch.cat([model(X[i:i + batch]) for i in range(0, len(X), batch)])


def run_epoch_eval(model, X, y):
    logits = predict(model, X)
    return F.cross_entropy(logits, y).item(), (logits.argmax(1) == y).float().mean().item()

# %% tags=["shot:program_02_training"]
opt = torch.optim.Adam(cnn.parameters(), lr=LR)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=CFG["epochs"])
hist = {k: [] for k in ["train_loss", "train_acc", "val_loss", "val_acc"]}
best_acc, best_state = -1, None
Xt, yt = D["train"]
t0 = time.perf_counter()
for ep in range(1, CFG["epochs"] + 1):
    cnn.train()
    perm = torch.randperm(len(yt), device=DEVICE)
    tot_loss, tot_correct = 0.0, 0
    for i in range(0, len(yt), BATCH):
        b = perm[i:i + BATCH]
        out = cnn(augment(Xt[b]))
        loss = F.cross_entropy(out, yt[b])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        tot_loss += loss.item() * len(b)
        tot_correct += (out.argmax(1) == yt[b]).sum().item()
    sched.step()
    vl, va = run_epoch_eval(cnn, *D["val"])
    hist["train_loss"].append(tot_loss / len(yt)); hist["train_acc"].append(tot_correct / len(yt))
    hist["val_loss"].append(vl); hist["val_acc"].append(va)
    if va > best_acc:
        best_acc, best_ep = va, ep
        best_state = {k: v.detach().clone() for k, v in cnn.state_dict().items()}
    print(f"epoch {ep:2d}/{CFG['epochs']}  train_loss={hist['train_loss'][-1]:.4f} train_acc={hist['train_acc'][-1]:.4f}"
          f"  val_loss={vl:.4f} val_acc={va:.4f}  lr={sched.get_last_lr()[0]:.2e}")
train_time = time.perf_counter() - t0
cnn.load_state_dict(best_state)
print(f"Training time: {train_time:.1f}s; best validation accuracy {best_acc:.4f} at epoch {best_ep} (weights restored)")

# %% tags=["shot:program_02_curves"]
ep_axis = np.arange(1, len(hist["train_acc"]) + 1)
fig, ax = plt.subplots(figsize=(7.5, 4.4))
plot_curves(ax, {"Training (augmented batches)": hist["train_acc"], "Validation": hist["val_acc"]}, "Epoch",
            "Accuracy", "Program 2E – CIFAR-10 CNN accuracy")
ax.axvline(best_ep, color="#666666", linestyle="--", linewidth=1)
save_fig(fig, os.path.join(OUT, "cnn_accuracy.png"))
fig, ax = plt.subplots(figsize=(7.5, 4.4))
plot_curves(ax, {"Training (augmented batches)": hist["train_loss"], "Validation": hist["val_loss"]}, "Epoch",
            "Cross-entropy loss", "Program 2E – CIFAR-10 CNN loss")
save_fig(fig, os.path.join(OUT, "cnn_loss.png"))

# %% [markdown]
# ### Test-set evaluation: accuracy, precision, recall, F1 and confusion matrix

# %% tags=["shot:program_02_evaluation"]
t1 = time.perf_counter()
test_logits = predict(cnn, D["test"][0])
infer_time = time.perf_counter() - t1
y_true = D["test"][1].cpu().numpy()
y_pred = test_logits.argmax(1).cpu().numpy()
probs = F.softmax(test_logits, 1).cpu().numpy()
m = classification_metrics(y_true, y_pred)
print(f"Test accuracy {m['accuracy']:.4f} | macro precision {m['precision_macro']:.4f} | macro recall "
      f"{m['recall_macro']:.4f} | macro F1 {m['f1_macro']:.4f} | inference {infer_time*1000:.0f} ms for {len(y_true)} images")
report = print_classification_report(y_true, y_pred, CIFAR_CLASSES)
with open(os.path.join(OUT, "classification_report.txt"), "w") as f:
    f.write(report)
cm = get_confusion_matrix(y_true, y_pred, 10)
plot_confusion_matrix(cm, CIFAR_CLASSES, "Program 2E – CIFAR-10 test confusion matrix (row-normalised)",
                      os.path.join(OUT, "confusion_matrix.png"), figsize=(9, 7.5))

# %% tags=["shot:program_02_predictions"]
rng = np.random.default_rng(7)
show = rng.choice(len(y_true), 16, replace=False)
fig, axes = plt.subplots(2, 8, figsize=(17, 5.2))
for ax, i in zip(axes.ravel(), show):
    ax.imshow(Xtest_all[te_idx][i]); ax.axis("off")
    ok = y_true[i] == y_pred[i]
    ax.set_title(f"true: {CIFAR_CLASSES[y_true[i]]}\npred: {CIFAR_CLASSES[y_pred[i]]} ({probs[i].max():.2f})",
                 fontsize=9, color="#191919" if ok else "#ec4647")
fig.suptitle("Program 2E – Sample test predictions (red title = misclassified; value = softmax probability)")
fig.tight_layout()
save_fig(fig, os.path.join(OUT, "sample_predictions.png"))

# Feature maps of the first two convolution layers for one test image
x0 = D["test"][0][show[:1]]
acts = {}
hooks = [cnn.features[1].register_forward_hook(lambda m, i, o: acts.__setitem__("conv1+ReLU", o)),
         cnn.features[6].register_forward_hook(lambda m, i, o: acts.__setitem__("conv3+ReLU (after pool1)", o))]
with torch.no_grad():
    cnn.eval(); cnn(x0)
for h in hooks:
    h.remove()
fig, axes = plt.subplots(3, 10, figsize=(16, 5.6))
axes[0, 0].imshow(Xtest_all[te_idx][show[0]]); axes[0, 0].set_title("input", fontsize=9)
for j in range(1, 10):
    axes[0, j].imshow(acts["conv1+ReLU"][0, j - 1].cpu(), cmap="viridis"); axes[0, j].set_title(f"conv1 #{j-1}", fontsize=9)
for j in range(10):
    axes[1, j].imshow(acts["conv1+ReLU"][0, 9 + j].cpu(), cmap="viridis"); axes[1, j].set_title(f"conv1 #{9+j}", fontsize=9)
    axes[2, j].imshow(acts["conv3+ReLU (after pool1)"][0, j].cpu(), cmap="viridis")
    axes[2, j].set_title(f"conv3 #{j} (16x16)", fontsize=9)
for ax in axes.ravel():
    ax.axis("off")
fig.suptitle(f"Program 2E – Learned feature maps for a test image (true class: {CIFAR_CLASSES[y_true[show[0]]]})")
fig.tight_layout()
save_fig(fig, os.path.join(OUT, "feature_maps.png"))

# %% [markdown]
# ### Saving metrics and the model card

# %% tags=["shot:program_02_final_metrics"]
METRICS.append({"experiment": "CIFAR-10 CNN", "run_mode": MODE, "train_size": len(tr_idx), "val_size": len(va_idx),
                "test_size": len(te_idx), "epochs": CFG["epochs"], "best_epoch": best_ep, "batch_size": BATCH,
                "optimizer": "Adam", "lr": LR, "lr_schedule": "cosine", "augmentation": "shift4+hflip",
                "params": count_parameters(cnn), "final_train_acc": hist["train_acc"][-1],
                "best_val_acc": best_acc, "test_accuracy": m["accuracy"], "test_precision_macro": m["precision_macro"],
                "test_recall_macro": m["recall_macro"], "test_f1_macro": m["f1_macro"],
                "test_f1_weighted": m["f1_weighted"], "train_time_s": train_time,
                "inference_ms_per_image": infer_time * 1000 / len(y_true), "seed": SEED})
for i, c in enumerate(CIFAR_CLASSES):
    tp = cm[i, i]
    METRICS.append({"experiment": f"per-class: {c}", "run_mode": MODE, "test_accuracy": tp / cm[i].sum(),
                    "test_precision_macro": tp / max(cm[:, i].sum(), 1)})
metrics_df = save_metrics(METRICS, os.path.join(OUT, "metrics.csv"), show=False)
print(metrics_df.head(1).T.to_string(header=False))

worst = sorted(range(10), key=lambda i: cm[i, i] / cm[i].sum())[:3]
card_md = f"""---
license: mit
tags: [image-classification, cifar10, pytorch, cnn, coursework]
datasets: [uoft-cs/cifar10]
metrics: [accuracy, f1]
---

# Model Card – CIFAR-10 Basic CNN (Program 2, 1BM25AI442)

## Model details
* **Model name:** `cifar10-basic-cnn-1bm25ai442`
* **Developed by:** Tejas Alai (USN 1BM25AI442), BMS College of Engineering – Deep Learning self-learning component.
* **Architecture:** 5 convolution layers (3×3 kernels, 32-32-64-64-128 filters, ReLU) with 3 max-pooling
  layers, followed by Dense(256)–ReLU–Dropout(0.5)–Dense(10)–Softmax. {count_parameters(cnn):,} trainable parameters.
* **Framework:** PyTorch {torch.__version__}. Not uploaded to the Hugging Face Hub (local coursework model).

## Intended use
Educational demonstration of a basic convolutional neural network for 32×32 colour image classification
into the 10 CIFAR-10 classes. **Not intended** for production use or for images outside the CIFAR-10 domain.

## Training data
`uoft-cs/cifar10` from the Hugging Face Hub: {len(tr_idx):,} training images and {len(va_idx):,} validation
images (stratified split of the official training set). Per-channel normalisation with training statistics,
random ±4 px translation and horizontal-flip augmentation.

## Training procedure
Adam (lr {LR}), cosine decay, batch {BATCH}, {CFG['epochs']} epochs (run mode `{MODE}`), seed {SEED};
weights from the best validation epoch ({best_ep}) retained. Training time {train_time:.0f} s on {DEVICE}.

## Evaluation (official CIFAR-10 test set, {len(te_idx):,} images)
| Metric | Value |
|---|---|
| Accuracy | {m['accuracy']:.4f} |
| Macro precision | {m['precision_macro']:.4f} |
| Macro recall | {m['recall_macro']:.4f} |
| Macro F1 | {m['f1_macro']:.4f} |

Weakest classes (per-class recall): {', '.join(f"{CIFAR_CLASSES[i]} ({cm[i, i]/cm[i].sum():.3f})" for i in worst)}.

## Limitations
* Low-resolution (32×32) inputs only; confuses visually similar classes (e.g. cat/dog, automobile/truck).
* Small, shallow model without batch normalisation; modern architectures reach considerably higher accuracy.
* CIFAR-10 contains a narrow, Western-centric set of everyday objects; predictions on other image
  distributions are unreliable.
"""
with open(os.path.join(HERE, "MODEL_CARD.md"), "w", encoding="utf-8") as f:
    f.write(card_md)
print("[saved] MODEL_CARD.md")

# %% [markdown]
# ## Conclusion
# * The Hugging Face Hub provides versioned dataset and model repositories; the `datasets` library loads,
#   caches, inspects and preprocesses public datasets in a few lines, and model cards document models.
# * Convolution and max pooling were implemented with plain NumPy loops and verified against an independent
#   vectorised NumPy formulation; the output sizes for every kernel/stride/padding combination match
#   $\lfloor (n+2p-k)/s \rfloor + 1$.
# * A basic five-convolution-layer CNN was trained on CIFAR-10; its measured test accuracy, precision,
#   recall, F1, confusion matrix and sample predictions are reported above and in `outputs/metrics.csv`.
