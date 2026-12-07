# %% [markdown]
# # Program 3 – Residual Connections: Plain vs Residual CNNs, Transfer Learning and Explainability
#
# | | |
# |---|---|
# | **Student** | Tejas Alai |
# | **USN** | 1BM25AI442 |
# | **Programme** | Third Year B.E., Artificial Intelligence and Machine Learning, BMS College of Engineering, Bengaluru |
# | **Subject** | Deep Learning – Self-Learning Component (Continuous Evaluation) |
# | **Framework** | Python, TensorFlow / Keras |
# | **Dataset** | CIFAR-10 (stratified subset) |
#
# This notebook is generated from `program_03.py` and runs top-to-bottom in Google Colab or locally
# without editing any paths. Run mode is selected with the environment variable `DL_RUN_MODE`
# (`smoke` = quick functional check with meaningless numbers, `demo` = the reported configuration,
# `full` = larger configuration, not executed for the submission).

# %% [markdown]
# ## 1. Aim
# To implement residual (skip) connections and compare plain and residual CNN architectures on
# CIFAR-10; to apply data augmentation and batch normalisation; to compare frozen feature extraction
# with partial fine-tuning of a pretrained lightweight CNN (MobileNetV2); and to explain the models
# with feature-map visualisations and Grad-CAM.
#
# ## 2. Objectives
# 1. Build a plain CNN (Conv – BN – ReLU – MaxPool – Flatten – Dense) and a residual CNN with
#    two-convolution residual blocks and 1×1 projection shortcuts, using the Functional API.
# 2. Train both under identical conditions and compare accuracy, loss, precision, recall, F1-score,
#    parameters, training time, confusion matrices and classification reports.
# 3. Measure the effect of data augmentation and batch normalisation (ablation) and of depth.
# 4. Transfer learning with ImageNet-pretrained MobileNetV2: frozen feature extraction vs partial
#    fine-tuning.
# 5. Visualise intermediate feature maps and Grad-CAM explanations for all model types.

# %% [markdown]
# ## 3. Theory
# **Plain CNN.** Stacked 3×3 convolutions learn local patterns; ReLU adds non-linearity; max pooling
# halves the resolution and adds small translation invariance; dense layers map the features to the
# 10 class scores.
#
# **Residual connections** (He et al., 2016). A residual block learns a residual function F(x) and
# outputs **y = ReLU(F(x) + x)**. If the identity is (close to) optimal, the block only has to push F
# towards zero, which is easier than learning an identity mapping with a stack of non-linear layers.
# During back-propagation ∂y/∂x = ∂F/∂x + I, so the gradient always has a direct path to earlier
# layers. When the number of channels changes, the shortcut becomes a **1×1 convolution projection**
# W_s x so that F(x) and W_s x have the same shape and can be added.
#
# **Batch normalisation** (Ioffe & Szegedy, 2015) normalises each channel over the mini-batch and then
# applies a learned scale γ and shift β. It keeps activations in a stable range, permits larger
# learning rates and acts as a mild regulariser. At inference time running averages of the statistics
# are used.
#
# **Data augmentation** creates label-preserving variations of the training images (flips, small
# rotations, shifts, zooms). The network rarely sees exactly the same image twice, so it is pushed to
# learn features that are invariant to these transformations instead of memorising pixels – this
# reduces overfitting. Augmentation is applied **only to the training set**.
#
# **Transfer learning.** MobileNetV2 (Sandler et al., 2018) is a lightweight ImageNet CNN built from
# inverted-residual blocks with linear bottlenecks and depthwise-separable convolutions.
# *Feature extraction* freezes the pretrained backbone and trains a new classifier on top of its
# features. *Partial fine-tuning* additionally unfreezes the last part of the backbone and trains it with
# a much smaller learning rate, adapting the high-level features to the new dataset.
#
# **Grad-CAM** (Selvaraju et al., 2017) weights each channel of a convolutional feature map by the
# average gradient of the class score with respect to that channel and sums them; after a ReLU this
# gives a coarse map of the image regions that increased the predicted class score.

# %% [markdown]
# ## 4. Required libraries and project set-up
# The first cell locates the project folder. In a fresh Google Colab runtime (where the repository is
# not present) it clones the public repository, so no paths have to be edited.

# %% tags=["shot:setup"]
import os
import re
import subprocess
import sys
from pathlib import Path

REPO_URL = "https://github.com/tejasalai25-collab/-Deep-Learning-Lab_USN-1BM25AI442.git"
PROGRAM_FOLDER = "Program_03_Residual_CNN_Transfer_Learning"


def find_program_dir():
    here = Path.cwd().resolve()
    for p in [here, *here.parents]:
        if p.name == PROGRAM_FOLDER and (p / "src" / "residual_cnn.py").exists():
            return p
        if (p / PROGRAM_FOLDER / "src" / "residual_cnn.py").exists():
            return p / PROGRAM_FOLDER
    return None


PROGRAM_DIR = find_program_dir()
if PROGRAM_DIR is None:  # e.g. Google Colab: fetch the repository once
    base = Path("/content") if Path("/content").exists() else Path.cwd()
    target = base / "Deep-Learning-Lab_USN-1BM25AI442"
    if not target.exists():
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(target)], check=True)
    PROGRAM_DIR = target / PROGRAM_FOLDER
REPO_ROOT = PROGRAM_DIR.parent
for p in (str(REPO_ROOT), str(PROGRAM_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)
os.chdir(PROGRAM_DIR)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

from shared.visualization_utils import PALETTE, save_fig, set_style
from src import data_loader as dl
from src import evaluation as ev
from src import explainability as xai
from src import plain_cnn, residual_cnn, training, transfer_learning as tl

set_style()
MODE = dl.get_run_mode()
CFG = dl.CONFIGS[MODE]
SEED = dl.SEED
RESULTS = {k: PROGRAM_DIR / "results" / k for k in ("graphs", "feature_maps", "gradcam", "comparison")}
OUTPUTS = PROGRAM_DIR / "outputs"            # model checkpoints (.keras, git-ignored)
for d in [*RESULTS.values(), OUTPUTS]:
    d.mkdir(parents=True, exist_ok=True)

training.set_global_seed(SEED)
env = training.environment_summary()
print(f"Run mode: {MODE}")
print(pd.Series(env).to_string())
print("Configuration:", CFG)

# %% [markdown]
# ## 5. Dataset loading
# CIFAR-10: 60,000 colour images of 32×32 pixels in 10 classes (50,000 official training and 10,000
# official test images). A reproducible, **stratified** subset is used: training and validation images
# are drawn without overlap from the official training set, test images from the official test set.

# %% tags=["shot:dataset"]
(x_full, y_full), (x_test_full, y_test_full) = dl.load_cifar10()
print("Official training set:", x_full.shape, y_full.shape, x_full.dtype)
print("Official test set:    ", x_test_full.shape, y_test_full.shape)
print("Classes:", dict(enumerate(dl.CLASS_NAMES)))

splits = dl.make_subsets(x_full, y_full, x_test_full, y_test_full,
                         CFG["n_train"], CFG["n_val"], CFG["n_test"], seed=SEED)
(x_tr, y_tr), (x_va, y_va), (x_te, y_te) = splits["train"], splits["val"], splits["test"]
dist = pd.DataFrame({name: dl.class_counts(y) for name, (_, y) in splits.items()},
                    index=dl.CLASS_NAMES)
dist.loc["total"] = dist.sum()
print(f"\nSubset shapes: train {x_tr.shape}, validation {x_va.shape}, test {x_te.shape}")
print("\nClass distribution per split (stratified):")
print(dist.to_string())

# %%
fig, axes = plt.subplots(3, 10, figsize=(14, 4.6))
for c in range(10):
    idx = np.where(y_tr == c)[0][:3]
    for r, i in enumerate(idx):
        axes[r, c].imshow(x_tr[i])
        axes[r, c].axis("off")
    axes[0, c].set_title(dl.CLASS_NAMES[c], fontsize=10)
fig.suptitle("CIFAR-10 training samples (3 per class)")
fig.tight_layout()
save_fig(fig, str(RESULTS["graphs"] / "dataset_samples.png"))

fig, ax = plt.subplots(figsize=(10, 3.6))
w = 0.27
for k, (name, (_, y)) in enumerate(splits.items()):
    ax.bar(np.arange(10) + (k - 1) * w, dl.class_counts(y), width=w, color=PALETTE[k], label=name)
ax.set_xticks(range(10), dl.CLASS_NAMES, rotation=20)
ax.set(title="Class distribution of the subsets", ylabel="Images")
ax.legend()
ax.grid(axis="x", visible=False)
save_fig(fig, str(RESULTS["graphs"] / "class_distribution.png"))

# %% [markdown]
# ## 6. Data preprocessing
# * Custom CNNs: pixels scaled to [0, 1] and standardised per channel with the **training-subset**
#   mean and standard deviation (no statistics from validation/test data).
# * MobileNetV2: images resized from 32×32 to the configured size and scaled to [−1, 1] with
#   `keras.applications.mobilenet_v2.preprocess_input`, exactly as during ImageNet pre-training.
# * Pipelines use `tf.data` with a seeded shuffle of the training set only.

# %%
MEAN, STD = dl.channel_stats(x_tr)
print("Training-subset channel mean:", MEAN.round(4), " std:", STD.round(4))
std_fn = dl.standardize_fn(MEAN, STD)
BATCH = CFG["batch_size"]

# %% [markdown]
# ## 7. Data augmentation
# Random horizontal flip, rotation (±0.05 turn ≈ ±18°), translation (±10 % ≈ ±3 px) and zoom (±10 %)
# with reflection padding, implemented with Keras preprocessing layers. They are applied inside the
# training pipeline only; validation and test images are never augmented.

# %% tags=["shot:augmentation"]
augment = dl.build_augmentation(SEED)
train_ds = dl.make_dataset(x_tr, y_tr, BATCH, std_fn, training=True, augment=augment)
train_ds_noaug = dl.make_dataset(x_tr, y_tr, BATCH, std_fn, training=True, augment=None)
train_eval_ds = dl.make_dataset(x_tr, y_tr, BATCH, std_fn)     # clean training images, for evaluation
val_ds = dl.make_dataset(x_va, y_va, BATCH, std_fn)
test_ds = dl.make_dataset(x_te, y_te, BATCH, std_fn)

demo_img = x_tr[np.where(y_tr == 7)[0][0]]          # a horse
batch = tf.repeat(tf.cast(demo_img[None], tf.float32), 7, axis=0)
aug_imgs = augment(batch, training=True).numpy()
print("Augmentation layers:", [l.name for l in augment.layers])
fig, axes = plt.subplots(1, 8, figsize=(13, 2.1))
axes[0].imshow(demo_img)
axes[0].set_title("original", fontsize=9)
for i in range(7):
    axes[i + 1].imshow(np.clip(aug_imgs[i], 0, 255).astype("uint8"))
    axes[i + 1].set_title(f"augmented {i + 1}", fontsize=9)
for ax in axes:
    ax.axis("off")
fig.suptitle("Data augmentation (training only)")
fig.tight_layout()
save_fig(fig, str(RESULTS["graphs"] / "augmentation_examples.png"))

# %% [markdown]
# ## 8. Plain CNN architecture
# 13 convolutional layers (stem + 3 stages × 2 blocks × 2 convolutions), each followed by batch
# normalisation and ReLU, max pooling after every stage, then Flatten → Dense(128) → Dropout(0.3) →
# Dense(10). The output layer returns logits; softmax is applied in the loss and at prediction time.

# %% tags=["shot:plain_model"]
RUNS = {}            # name -> dict(model, result, metrics ...)


def build(kind, **kw):
    training.set_global_seed(SEED)       # identical initial seed for every model
    fn = plain_cnn.build_plain_cnn if kind == "plain" else residual_cnn.build_residual_cnn
    return fn(input_shape=(32, 32, 3), num_classes=10, **kw)


plain = build("plain", name="plain_cnn")
plain.summary(line_length=100, expand_nested=False, show_trainable=False)
print("Parameters:", training.count_params(plain))

# %% [markdown]
# ## 9. Plain CNN training
# Adam (learning rate 1e-3), batch size 64, sparse categorical cross-entropy, early stopping on the
# validation accuracy (best weights restored), learning-rate halving on validation-loss plateaus and
# checkpointing of the best model to `outputs/`.


# %%
def run_experiment(name, model, train_data, lr=None, epochs=None, patience=None):
    training.compile_model(model, lr or CFG["cnn_lr"])
    print(f"\n=== {name}: {training.count_params(model)['trainable_params']:,} trainable parameters ===")
    res = training.train_model(model, train_data, val_ds, epochs=epochs or CFG["cnn_epochs"],
                               patience=patience or CFG["patience"],
                               checkpoint_path=str(OUTPUTS / (re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") + ".keras")))
    print(f"{name}: {res['epochs_run']} epochs, best epoch {res['best_epoch']}, "
          f"best val acc {res['best_val_accuracy']:.4f}, time {res['train_time_s']:.1f}s")
    RUNS[name] = {"model": model, "result": res}
    return res


# %% tags=["shot:plain_training"]
run_experiment("Plain CNN", plain, train_ds)

# %% [markdown]
# ## 10. Residual CNN architecture
# Same stem, stages, pooling and head as the plain CNN. Each block computes Conv-BN-ReLU-Conv-BN on
# the residual branch, adds the shortcut and then applies ReLU. The first block of stages 2 and 3
# changes 32→64 and 64→128 channels, so its shortcut is a 1×1 convolution + BN projection; all other
# shortcuts are identities. A shape check inside `residual_block` guarantees that both tensors match
# before the `Add`.

# %% tags=["shot:residual_model"]
residual = build("residual", name="residual_cnn")
residual.summary(line_length=100, show_trainable=False)
print("Parameters:", training.count_params(residual))
print("Skip connections:", residual_cnn.count_skip_connections(residual))
blk = [l.name for l in residual.layers if l.name.startswith("stage2_block1")]
print("Layers of the first stage-2 block (projection shortcut):", blk)

# %% [markdown]
# ## 11. Residual CNN training
# Identical data, split, augmentation, optimiser, learning rate, batch size, callbacks and seed as the
# plain CNN.

# %% tags=["shot:residual_training"]
run_experiment("Residual CNN", residual, train_ds)

# %% [markdown]
# ## 12. Plain versus residual comparison
# Test-set evaluation (2,000 unseen images in demo mode) with accuracy, macro precision / recall / F1,
# test loss, trainable parameters and training time.


# %%
def evaluate(name, model, ds_test, ds_train_eval=None):
    y_true, y_pred, probs = ev.predict(model, ds_test)
    m = ev.compute_metrics(y_true, y_pred)
    m["test_loss"] = float(-np.mean(np.log(probs[np.arange(len(y_true)), y_true] + 1e-12)))
    if ds_train_eval is not None:
        yt, yp, _ = ev.predict(model, ds_train_eval)
        m["train_accuracy"] = float(np.mean(yt == yp))
    r = RUNS[name]["result"]
    best = r["best_epoch"] - 1 - r.get("initial_epoch", 0)
    m.update({"val_accuracy": r["history"]["val_accuracy"][best],
              "val_loss": r["history"]["val_loss"][best],
              "trainable_params": training.count_params(model)["trainable_params"],
              "train_time_s": r["train_time_s"], "epochs_run": r["epochs_run"],
              "best_epoch": r["best_epoch"]})
    RUNS[name].update({"metrics": m, "y_true": y_true, "y_pred": y_pred,
                       "cm": ev.confusion_matrix(y_true, y_pred, labels=range(10))})
    return m


def metrics_table(names):
    rows = []
    for n in names:
        m = RUNS[n]["metrics"]
        rows.append({"model": n, **{k: m[k] for k in ["test_accuracy", "precision_macro", "recall_macro",
                     "f1_macro", "test_loss", "train_accuracy", "val_accuracy", "val_loss",
                     "trainable_params", "train_time_s", "epochs_run", "best_epoch"] if k in m}})
    return pd.DataFrame(rows)


# %% tags=["shot:plain_vs_residual"]
for n in ["Plain CNN", "Residual CNN"]:
    evaluate(n, RUNS[n]["model"], test_ds, train_eval_ds)
pr = metrics_table(["Plain CNN", "Residual CNN"])
print(pr.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
for n in ["Plain CNN", "Residual CNN"]:
    print(f"\n{n} – classification report (test subset)")
    print(ev.report_text(RUNS[n]["y_true"], RUNS[n]["y_pred"], dl.CLASS_NAMES))
    print("Most frequent confusions:", ev.most_confused(RUNS[n]["cm"], dl.CLASS_NAMES))

# %%
ev.plot_histories({n: RUNS[n]["result"]["history"] for n in ["Plain CNN", "Residual CNN"]},
                  "Plain vs residual CNN (13 conv layers, BN + augmentation)",
                  str(RESULTS["graphs"] / "plain_vs_residual_curves.png"))
ev.plot_confusion_matrices({n: RUNS[n]["cm"] for n in ["Plain CNN", "Residual CNN"]}, dl.CLASS_NAMES,
                           str(RESULTS["comparison"] / "confusion_matrices_plain_vs_residual.png"))

# %%
d = pr.set_index("model")
diff = d.loc["Residual CNN", "test_accuracy"] - d.loc["Plain CNN", "test_accuracy"]
print("Observations from this run:")
print(f"* Test accuracy: plain {d.loc['Plain CNN', 'test_accuracy']:.4f}, residual "
      f"{d.loc['Residual CNN', 'test_accuracy']:.4f} ({diff * 100:+.2f} percentage points for the residual CNN).")
print(f"* Macro F1: plain {d.loc['Plain CNN', 'f1_macro']:.4f}, residual {d.loc['Residual CNN', 'f1_macro']:.4f}.")
print(f"* Trainable parameters: plain {int(d.loc['Plain CNN', 'trainable_params']):,}, residual "
      f"{int(d.loc['Residual CNN', 'trainable_params']):,} (difference = the two 1x1 projection shortcuts).")
for n in ["Plain CNN", "Residual CNN"]:
    print(f"* {n}: train accuracy (clean images) {d.loc[n, 'train_accuracy']:.4f} vs validation "
          f"{d.loc[n, 'val_accuracy']:.4f} -> generalisation gap {d.loc[n, 'train_accuracy'] - d.loc[n, 'val_accuracy']:.4f}; "
          f"best epoch {int(d.loc[n, 'best_epoch'])} of {int(d.loc[n, 'epochs_run'])}; {d.loc[n, 'train_time_s']:.0f}s.")

# %% [markdown]
# ### 12b. Effect of depth (supporting experiment)
# Residual connections are motivated by the *degradation problem*: deeper plain networks become harder
# to optimise. The same comparison is repeated with more blocks per stage (25 convolutional layers in
# demo mode) under identical training conditions.

# %% tags=["shot:depth"]
if CFG["run_depth_study"]:
    nb = CFG["deep_blocks"]
    n_conv = 1 + 3 * nb * 2
    deep_names = [f"Plain CNN ({n_conv} conv)", f"Residual CNN ({n_conv} conv)"]
    run_experiment(deep_names[0], build("plain", blocks_per_stage=nb, name="plain_deep"), train_ds)
    run_experiment(deep_names[1], build("residual", blocks_per_stage=nb, name="residual_deep"), train_ds)
    for n in deep_names:
        evaluate(n, RUNS[n]["model"], test_ds, train_eval_ds)
    depth_tbl = metrics_table(["Plain CNN", "Residual CNN", *deep_names])
    depth_tbl.insert(1, "conv_layers", [13, 13, n_conv, n_conv])
    print(depth_tbl[["model", "conv_layers", "test_accuracy", "f1_macro", "train_accuracy", "val_accuracy",
                     "trainable_params", "train_time_s", "best_epoch"]].to_string(index=False,
                                                                                  float_format=lambda v: f"{v:.4f}"))
    ev.plot_histories({n: RUNS[n]["result"]["history"] for n in ["Plain CNN", "Residual CNN", *deep_names]},
                      "Depth study: plain vs residual at 13 and 25 convolutional layers",
                      str(RESULTS["graphs"] / "depth_study_curves.png"))

# %% [markdown]
# ### 12c. Data augmentation and batch normalisation – ablation
# Both architectures are retrained (same seed and settings) **without augmentation** and **without
# batch normalisation** (convolutions then use a bias). Comparing these runs with the main models shows
# what each technique contributes on this subset.

# %% tags=["shot:ablation"]
if CFG["run_ablations"]:
    run_experiment("Plain CNN – no augmentation", build("plain", name="plain_noaug"), train_ds_noaug)
    run_experiment("Residual CNN – no augmentation", build("residual", name="residual_noaug"), train_ds_noaug)
    run_experiment("Plain CNN – no BN", build("plain", use_bn=False, name="plain_nobn"), train_ds)
    run_experiment("Residual CNN – no BN", build("residual", use_bn=False, name="residual_nobn"), train_ds)
    abl_names = ["Plain CNN", "Plain CNN – no augmentation", "Plain CNN – no BN",
                 "Residual CNN", "Residual CNN – no augmentation", "Residual CNN – no BN"]
    for n in abl_names[1:3] + abl_names[4:]:
        evaluate(n, RUNS[n]["model"], test_ds, train_eval_ds)
    abl = metrics_table(abl_names)
    abl["gap_train_minus_val"] = abl["train_accuracy"] - abl["val_accuracy"]
    print(abl[["model", "test_accuracy", "f1_macro", "train_accuracy", "val_accuracy", "gap_train_minus_val",
               "test_loss", "best_epoch", "epochs_run", "train_time_s"]].to_string(index=False,
                                                                                    float_format=lambda v: f"{v:.4f}"))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), sharey=True)
    for ax, arch in zip(axes, ["Plain CNN", "Residual CNN"]):
        for i, (suffix, label) in enumerate([("", "BN + augmentation"), (" – no augmentation", "no augmentation"),
                                             (" – no BN", "no batch norm")]):
            h = RUNS[arch + suffix]["result"]["history"]
            ep = np.arange(1, len(h["loss"]) + 1)
            ax.plot(ep, h["val_accuracy"], color=PALETTE[i], label=f"{label} – validation")
            ax.plot(ep, h["accuracy"], color=PALETTE[i], ls=":", lw=1.4, label=f"{label} – train")
        ax.set(title=arch, xlabel="Epoch", ylabel="Accuracy")
        ax.legend(fontsize=8.5)
    fig.suptitle("Ablation: data augmentation and batch normalisation")
    fig.tight_layout()
    save_fig(fig, str(RESULTS["graphs"] / "augmentation_bn_ablation.png"))
    a = abl.set_index("model")
    print("\nObservations from this run:")
    for arch in ["Plain CNN", "Residual CNN"]:
        print(f"* {arch}: removing augmentation changes test accuracy by "
              f"{(a.loc[arch + ' – no augmentation', 'test_accuracy'] - a.loc[arch, 'test_accuracy']) * 100:+.2f} pts "
              f"and the train-validation gap from {a.loc[arch, 'gap_train_minus_val']:.3f} to "
              f"{a.loc[arch + ' – no augmentation', 'gap_train_minus_val']:.3f}; removing BN changes test accuracy by "
              f"{(a.loc[arch + ' – no BN', 'test_accuracy'] - a.loc[arch, 'test_accuracy']) * 100:+.2f} pts.")

# %% [markdown]
# ## 13. MobileNetV2 – frozen feature extraction
# MobileNetV2 with ImageNet weights, `include_top=False` (original 1000-class head removed), all
# backbone layers frozen and called with `training=False`. New head: GlobalAveragePooling2D →
# Dropout(0.2) → Dense(10). Only the head is trained (Adam, learning rate 1e-3). Images are resized to
# the configured size (128×128 in demo mode); the same training-only augmentation is applied before
# resizing.

# %% tags=["shot:tl_frozen"]
IMG = CFG["tl_img_size"]
mnet_fn = dl.mobilenet_preprocess_fn(IMG)
tl_train_ds = dl.make_dataset(x_tr, y_tr, BATCH, mnet_fn, training=True, augment=augment)
tl_val_ds = dl.make_dataset(x_va, y_va, BATCH, mnet_fn)
tl_test_ds = dl.make_dataset(x_te, y_te, BATCH, mnet_fn)

training.set_global_seed(SEED)
mnet, backbone = tl.build_mobilenetv2_classifier(IMG, 10)
print(f"Backbone: {backbone.name}, {len(backbone.layers)} layers, output {backbone.output.shape}")
print("Parameters (frozen backbone):", training.count_params(mnet))
training.compile_model(mnet, CFG["tl_frozen_lr"])
res_frozen = training.train_model(mnet, tl_train_ds, tl_val_ds, epochs=CFG["tl_frozen_epochs"],
                                  patience=CFG["patience"], checkpoint_path=str(OUTPUTS / "mobilenetv2_frozen.keras"))
RUNS["MobileNetV2 frozen"] = {"model": mnet, "result": res_frozen}
print(f"Frozen: {res_frozen['epochs_run']} epochs, best epoch {res_frozen['best_epoch']}, "
      f"best val acc {res_frozen['best_val_accuracy']:.4f}, time {res_frozen['train_time_s']:.1f}s")
m_frozen = evaluate("MobileNetV2 frozen", mnet, tl_test_ds, dl.make_dataset(x_tr, y_tr, BATCH, mnet_fn))
print({k: round(v, 4) if isinstance(v, float) else v for k, v in m_frozen.items()})

# %% [markdown]
# ## 14. MobileNetV2 – partial fine-tuning
# Starting from the feature-extraction model (pretrained backbone + trained head), the layers from
# `block_13_expand` onwards (the last four inverted-residual blocks and the final 1×1 convolution) are
# unfrozen. Earlier layers stay frozen, and **all BatchNormalization layers stay frozen** and run in
# inference mode, so their ImageNet statistics are not disturbed by small CIFAR batches. The model is
# **recompiled** (required after changing `trainable`) with a 100× lower learning rate (1e-5).

# %% tags=["shot:tl_finetune"]
info = tl.unfreeze_top_layers(backbone, CFG["tl_finetune_from"])
print("Unfreezing:", info)
training.compile_model(mnet, CFG["tl_finetune_lr"])
print("Parameters (partially unfrozen):", training.count_params(mnet))
res_ft = training.train_model(mnet, tl_train_ds, tl_val_ds, epochs=CFG["tl_finetune_epochs"],
                              patience=CFG["patience"], checkpoint_path=str(OUTPUTS / "mobilenetv2_finetuned.keras"),
                              initial_epoch=res_frozen["epochs_run"])
res_ft["initial_epoch"] = res_frozen["epochs_run"]
res_ft["stage_time_s"] = res_ft["train_time_s"]
res_ft["train_time_s"] = res_frozen["train_time_s"] + res_ft["stage_time_s"]   # total, both stages
RUNS["MobileNetV2 fine-tuned"] = {"model": mnet, "result": res_ft}
print(f"Fine-tuning: {res_ft['epochs_run']} epochs, best epoch {res_ft['best_epoch']}, "
      f"best val acc {res_ft['best_val_accuracy']:.4f}, stage time {res_ft['stage_time_s']:.1f}s")
m_ft = evaluate("MobileNetV2 fine-tuned", mnet, tl_test_ds, dl.make_dataset(x_tr, y_tr, BATCH, mnet_fn))
print({k: round(v, 4) if isinstance(v, float) else v for k, v in m_ft.items()})

# %% [markdown]
# ## 15. Transfer-learning comparison
# Training time of the fine-tuned model is the **total** of both stages (it starts from the frozen model).

# %% tags=["shot:tl_comparison"]
tl_tbl = metrics_table(["MobileNetV2 frozen", "MobileNetV2 fine-tuned"])
print(tl_tbl.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
for n in ["MobileNetV2 frozen", "MobileNetV2 fine-tuned"]:
    print(f"\n{n} – classification report")
    print(ev.report_text(RUNS[n]["y_true"], RUNS[n]["y_pred"], dl.CLASS_NAMES))

hf, hft = res_frozen["history"], res_ft["history"]
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
e1 = np.arange(1, len(hf["loss"]) + 1)
e2 = np.arange(len(hf["loss"]) + 1, len(hf["loss"]) + len(hft["loss"]) + 1)
for ax, key, lab in [(axes[0], "accuracy", "Accuracy"), (axes[1], "loss", "Cross-entropy loss")]:
    ax.plot(e1, hf[key], color=PALETTE[0], label="frozen – train")
    ax.plot(e1, hf["val_" + key], color=PALETTE[0], ls="--", label="frozen – validation")
    ax.plot(e2, hft[key], color=PALETTE[1], label="fine-tuning – train")
    ax.plot(e2, hft["val_" + key], color=PALETTE[1], ls="--", label="fine-tuning – validation")
    ax.axvline(len(hf["loss"]) + 0.5, color="#666666", lw=1, ls=":")
    ax.set(title=lab, xlabel="Epoch", ylabel=lab)
    ax.legend(fontsize=8.5)
fig.suptitle("MobileNetV2: frozen feature extraction, then partial fine-tuning")
fig.tight_layout()
save_fig(fig, str(RESULTS["graphs"] / "transfer_learning_curves.png"))
t = tl_tbl.set_index("model")
print("Observations from this run:")
print(f"* Fine-tuning changed test accuracy from {t.loc['MobileNetV2 frozen', 'test_accuracy']:.4f} to "
      f"{t.loc['MobileNetV2 fine-tuned', 'test_accuracy']:.4f} "
      f"({(t.loc['MobileNetV2 fine-tuned', 'test_accuracy'] - t.loc['MobileNetV2 frozen', 'test_accuracy']) * 100:+.2f} pts), "
      f"with {int(t.loc['MobileNetV2 fine-tuned', 'trainable_params']):,} instead of "
      f"{int(t.loc['MobileNetV2 frozen', 'trainable_params']):,} trainable parameters.")

# %% [markdown]
# ## 16. Feature-map visualisation
# Activations of the stem and of the last layer of each stage for one test image. For every layer the
# eight channels with the highest mean activation are shown. Early layers respond to colours, edges and
# simple textures at full resolution; deeper layers have lower resolution and respond to larger, more
# abstract parts of the object.

# %% tags=["shot:feature_maps"]
fm_idx = int(np.where(y_te == 7)[0][0])          # first horse in the test subset
fm_raw = x_te[fm_idx]
fm_in = std_fn(tf.cast(fm_raw[None], tf.float32)).numpy()
layers_to_show = plain_cnn.stage_output_names(3)
for n, fname in [("Plain CNN", "plain_cnn_feature_maps.png"), ("Residual CNN", "residual_cnn_feature_maps.png")]:
    maps = xai.feature_maps(RUNS[n]["model"], layers_to_show, fm_in)
    print(n, {k: v.shape for k, v in maps.items()})
    xai.plot_feature_maps(fm_raw, maps, f"{n} – feature maps (test image: {dl.CLASS_NAMES[y_te[fm_idx]]})",
                          str(RESULTS["feature_maps"] / fname))

# %% [markdown]
# ## 17. Grad-CAM
# Target layers: the last convolutional stage (`stage3_out`, 8×8) for the custom CNNs and `out_relu`
# (the final 1×1-convolution activation of MobileNetV2, 4×4 at 128×128 input) for the transfer-learning
# model. The class score is the logit of the **predicted** class. Heatmaps are normalised to [0, 1],
# bilinearly resized to the image and overlaid.

# %% tags=["shot:gradcam"]
gc_classes = [0, 1, 2, 3, 7, 8]                  # airplane, automobile, bird, cat, horse, ship
gc_idx = [int(np.where(y_te == c)[0][0]) for c in gc_classes]
gc_raw = x_te[gc_idx]
GRADCAM = {}
for n, layer in [("Plain CNN", "stage3_out"), ("Residual CNN", "stage3_out")]:
    out = []
    for img, yt in zip(gc_raw, y_te[gc_idx]):
        hm, ci, prob = xai.gradcam(RUNS[n]["model"], std_fn(tf.cast(img[None], tf.float32)).numpy(), layer)
        out.append({"heatmap": hm, "pred": ci, "conf": float(prob[ci]), "true": int(yt)})
    GRADCAM[n] = out
out = []
for img, yt in zip(gc_raw, y_te[gc_idx]):
    hm, ci, prob = xai.gradcam_nested(mnet, backbone, mnet_fn(tf.cast(img[None], tf.float32)).numpy())
    out.append({"heatmap": hm, "pred": ci, "conf": float(prob[ci]), "true": int(yt)})
GRADCAM["MobileNetV2 fine-tuned"] = out

for n, fname in [("Plain CNN", "plain_cnn_gradcam.png"), ("Residual CNN", "residual_cnn_gradcam.png"),
                 ("MobileNetV2 fine-tuned", "mobilenetv2_gradcam.png")]:
    xai.plot_gradcam_rows(gc_raw, GRADCAM[n], dl.CLASS_NAMES, f"Grad-CAM – {n}", str(RESULTS["gradcam"] / fname))
xai.plot_gradcam_comparison(gc_raw, GRADCAM, dl.CLASS_NAMES, str(RESULTS["gradcam"] / "gradcam_comparison.png"))

# %%
print("Grad-CAM sanity check – does the heatmap change with the target class?")
for n in ["Plain CNN", "Residual CNN"]:
    x0 = std_fn(tf.cast(gc_raw[0][None], tf.float32)).numpy()
    h_pred, c_pred, _ = xai.gradcam(RUNS[n]["model"], x0, "stage3_out")
    other = (c_pred + 1) % 10
    h_other, _, _ = xai.gradcam(RUNS[n]["model"], x0, "stage3_out", class_index=other)
    corr = np.corrcoef(h_pred.ravel(), h_other.ravel())[0, 1] if h_other.max() > 0 else float("nan")
    print(f"* {n}: correlation between the map for '{dl.CLASS_NAMES[c_pred]}' and for "
          f"'{dl.CLASS_NAMES[other]}' = {corr:.3f}")
for n, res in GRADCAM.items():
    acc = np.mean([r["pred"] == r["true"] for r in res])
    print(f"* {n}: {acc * 100:.0f}% of the {len(res)} Grad-CAM images classified correctly")

# %% [markdown]
# ## 18. Performance evaluation – consolidated comparison
# All four main models evaluated on the same test subset.

# %% tags=["shot:final_comparison"]
MAIN = ["Plain CNN", "Residual CNN", "MobileNetV2 frozen", "MobileNetV2 fine-tuned"]
final = metrics_table(MAIN)
print(final.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
ev.save_table(metrics_table(list(n for n in RUNS if "metrics" in RUNS[n])),
              str(RESULTS["comparison"] / "metrics.csv"), str(RESULTS["comparison"] / "metrics_all_runs.md"))
pretty = final.set_index("model")[["test_accuracy", "precision_macro", "recall_macro", "f1_macro",
                                   "test_loss", "train_time_s", "trainable_params"]].T
pretty.index = ["Test accuracy", "Precision (macro)", "Recall (macro)", "F1-score (macro)", "Test loss",
                "Training time (s)", "Trainable parameters"]
with open(RESULTS["comparison"] / "comparison_table.md", "w", encoding="utf-8") as f:
    f.write(pretty.to_markdown(floatfmt=".4f") + "\n")
with open(RESULTS["comparison"] / "classification_reports.txt", "w", encoding="utf-8") as f:
    for n in MAIN:
        f.write(f"===== {n} =====\n{ev.report_text(RUNS[n]['y_true'], RUNS[n]['y_pred'], dl.CLASS_NAMES)}\n")
print(pretty.to_string(float_format=lambda v: f"{v:.4f}"))

# %%
names = ["Plain", "Residual", "MNetV2 frozen", "MNetV2 fine-tuned"]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
ev.bar_panel(axes[0], names, final["test_accuracy"], "Test accuracy", ylim=(0, 1.08), ylabel="Accuracy")
ev.bar_panel(axes[1], names, final["f1_macro"], "Macro F1-score", ylim=(0, 1.08), ylabel="F1")
fig.suptitle("Accuracy comparison (test subset)")
fig.tight_layout()
save_fig(fig, str(RESULTS["comparison"] / "accuracy_comparison.png"))

fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
ev.bar_panel(axes[0], names, final["test_loss"], "Test loss", ylabel="Cross-entropy")
hist_all = {"Plain CNN": RUNS["Plain CNN"]["result"]["history"], "Residual CNN": RUNS["Residual CNN"]["result"]["history"],
            "MobileNetV2 (frozen → fine-tuned)": {k: hf[k] + hft[k] for k in ["val_loss"]}}
for i, (n, h) in enumerate(hist_all.items()):
    axes[1].plot(np.arange(1, len(h["val_loss"]) + 1), h["val_loss"], color=PALETTE[i], label=n)
axes[1].set(title="Validation loss per epoch", xlabel="Epoch", ylabel="Cross-entropy")
axes[1].legend()
fig.suptitle("Loss comparison")
fig.tight_layout()
save_fig(fig, str(RESULTS["comparison"] / "loss_comparison.png"))

fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
ev.bar_panel(axes[0], names, final["test_accuracy"], "Test accuracy", ylim=(0, 1.08))
ev.bar_panel(axes[1], names, final["trainable_params"] / 1e6, "Trainable parameters (millions)", fmt="{:.2f}M")
ev.bar_panel(axes[2], names, final["train_time_s"], "Training time (s)", fmt="{:.0f}s")
fig.suptitle("Model comparison: accuracy, size and cost")
fig.tight_layout()
save_fig(fig, str(RESULTS["comparison"] / "model_comparison.png"))
ev.plot_confusion_matrices({n: RUNS[n]["cm"] for n in MAIN}, dl.CLASS_NAMES,
                           str(RESULTS["comparison"] / "confusion_matrices.png"))

# %% [markdown]
# ## 19. Results and discussion
# The numbers printed above are the measured results of this run. A written discussion of the demo-run
# results (plain vs residual, depth, augmentation / batch-norm ablation, frozen vs fine-tuned transfer
# learning, feature maps and Grad-CAM) is in `README.md`, `documentation/Program_3_Report.md` and
# `documentation/observations.md` of this program folder.

# %% tags=["shot:summary"]
summary = metrics_table([n for n in RUNS if "metrics" in RUNS[n]])
print(f"Run mode: {MODE} | train/val/test = {len(y_tr)}/{len(y_va)}/{len(y_te)} | seed {SEED}")
print(summary[["model", "test_accuracy", "f1_macro", "trainable_params", "train_time_s", "best_epoch",
               "epochs_run"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
best = summary.loc[summary["val_accuracy"].idxmax(), "model"]
print(f"\nModel with the highest validation accuracy: {best}")

# %% [markdown]
# ## 20. Conclusion
# The experiment implemented a plain CNN and a residual CNN with identical layers apart from the skip
# connections, studied data augmentation, batch normalisation and depth, compared frozen and partially
# fine-tuned MobileNetV2 transfer learning, and explained the predictions with feature maps and Grad-CAM.
# The measured conclusions for the reported demo run are summarised in the program `README.md`.
