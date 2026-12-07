"""Feature-map visualisation and Grad-CAM (Selvaraju et al., 2017) for Keras models.

Grad-CAM for a target class c and a convolutional feature map A (H x W x K):
    alpha_k = mean_{i,j} d y_c / d A_ij^k          (global-average-pooled gradients)
    L_c     = ReLU( sum_k alpha_k * A^k )          (coarse H x W localisation map)
y_c is the class *logit* (before softmax), as in the original paper. The map is normalised to
[0, 1], resized to the input resolution and overlaid on the image.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras

from shared.visualization_utils import save_fig

HEATMAP_CMAP = "inferno"   # perceptually uniform: dark = low, bright = high importance


# ----------------------------------------------------------------------------- feature maps
def feature_maps(model: keras.Model, layer_names: Sequence[str], x: np.ndarray) -> Dict[str, np.ndarray]:
    """Activations of the named layers for a batch x (already preprocessed)."""
    probe = keras.Model(model.input, [model.get_layer(n).output for n in layer_names])
    outs = probe(x, training=False)
    if not isinstance(outs, (list, tuple)):
        outs = [outs]
    return {n: o.numpy() for n, o in zip(layer_names, outs)}


def plot_feature_maps(image_raw: np.ndarray, maps: Dict[str, np.ndarray], title: str, path: str,
                      n_channels: int = 8, show: bool = True):
    """Original image + the n most active channels of every requested layer (one row per layer)."""
    rows = len(maps)
    fig, axes = plt.subplots(rows, n_channels + 1, figsize=(1.55 * (n_channels + 1), 1.75 * rows))
    for r, (name, fmap) in enumerate(maps.items()):
        a = fmap[0]
        order = np.argsort(a.mean(axis=(0, 1)))[::-1][:n_channels]   # most active channels first
        ax0 = axes[r, 0]
        if r == 0:
            ax0.imshow(image_raw)
            ax0.set_title("input", fontsize=9)
        ax0.axis("off")
        for c, ch in enumerate(order, start=1):
            ax = axes[r, c]
            ax.imshow(a[:, :, ch], cmap="viridis")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            if c == 1:
                ax.set_ylabel(f"{name}\n{a.shape[0]}x{a.shape[1]}x{a.shape[2]}", fontsize=8.5)
            ax.set_title(f"ch {ch}", fontsize=7.5)
    fig.suptitle(title)
    fig.tight_layout()
    return save_fig(fig, path, show)


# ----------------------------------------------------------------------------- Grad-CAM
def _normalise(cam: tf.Tensor) -> np.ndarray:
    cam = tf.nn.relu(cam)
    mx = tf.reduce_max(cam)
    return (cam / mx).numpy() if float(mx) > 0 else cam.numpy()


def gradcam(model: keras.Model, x: np.ndarray, conv_layer: str,
            class_index: Optional[int] = None):
    """Grad-CAM for a flat functional model. Returns (heatmap HxW in [0,1], class index, probs)."""
    grad_model = keras.Model(model.input, [model.get_layer(conv_layer).output, model.output])
    x = tf.convert_to_tensor(x[None] if x.ndim == 3 else x)
    with tf.GradientTape() as tape:
        conv_out, logits = grad_model(x, training=False)
        if class_index is None:
            class_index = int(tf.argmax(logits[0]))
        score = logits[:, class_index]
    grads = tape.gradient(score, conv_out)                     # dy_c / dA
    weights = tf.reduce_mean(grads, axis=(1, 2))               # alpha_k
    cam = tf.reduce_sum(conv_out * weights[:, None, None, :], axis=-1)[0]
    return _normalise(cam), class_index, tf.nn.softmax(logits[0]).numpy()


def gradcam_nested(model: keras.Model, backbone: keras.Model, x: np.ndarray,
                   class_index: Optional[int] = None):
    """Grad-CAM for a model of the form  input -> backbone -> head layers  (transfer learning).
    The backbone output (MobileNetV2 'out_relu') is the target feature map; the head layers are
    re-applied inside the tape so the gradient flows from the logit to that feature map."""
    head = model.layers[model.layers.index(backbone) + 1:]
    x = tf.convert_to_tensor(x[None] if x.ndim == 3 else x)
    with tf.GradientTape() as tape:
        conv_out = backbone(x, training=False)
        tape.watch(conv_out)
        y = conv_out
        for layer in head:
            y = layer(y, training=False)
        if class_index is None:
            class_index = int(tf.argmax(y[0]))
        score = y[:, class_index]
    grads = tape.gradient(score, conv_out)
    weights = tf.reduce_mean(grads, axis=(1, 2))
    cam = tf.reduce_sum(conv_out * weights[:, None, None, :], axis=-1)[0]
    return _normalise(cam), class_index, tf.nn.softmax(y[0]).numpy()


def upsample(heatmap: np.ndarray, size: int) -> np.ndarray:
    return tf.image.resize(heatmap[..., None], (size, size), method="bilinear").numpy()[..., 0]


def overlay(image_raw: np.ndarray, heatmap_up: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend an RGB uint8 image with a colour-mapped heatmap of the same size."""
    colored = plt.get_cmap(HEATMAP_CMAP)(heatmap_up)[..., :3]
    return np.clip((1 - alpha) * image_raw / 255.0 + alpha * colored, 0, 1)


def plot_gradcam_rows(images_raw: np.ndarray, results: List[Dict], class_names: Sequence[str],
                      title: str, path: str, display_size: int = 128, show: bool = True):
    """One row per image: original | heatmap | overlay (with true / predicted label and confidence)."""
    n = len(images_raw)
    fig, axes = plt.subplots(n, 3, figsize=(7.2, 2.45 * n))
    axes = np.atleast_2d(axes)
    for i, (img, res) in enumerate(zip(images_raw, results)):
        big = tf.image.resize(img, (display_size, display_size), method="bilinear").numpy().astype("uint8")
        hm = upsample(res["heatmap"], display_size)
        axes[i, 0].imshow(big)
        axes[i, 0].set_title(f"true: {class_names[res['true']]}", fontsize=9)
        axes[i, 1].imshow(hm, cmap=HEATMAP_CMAP, vmin=0, vmax=1)
        axes[i, 1].set_title(f"Grad-CAM ({res['heatmap'].shape[0]}x{res['heatmap'].shape[1]})", fontsize=9)
        ok = "✓" if res["pred"] == res["true"] else "✗"
        axes[i, 2].imshow(overlay(big, hm))
        axes[i, 2].set_title(f"pred: {class_names[res['pred']]} {res['conf']:.2f} {ok}", fontsize=9)
        for ax in axes[i]:
            ax.axis("off")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    return save_fig(fig, path, show)


def plot_gradcam_comparison(images_raw: np.ndarray, per_model: Dict[str, List[Dict]],
                            class_names: Sequence[str], path: str, display_size: int = 128,
                            show: bool = True):
    """Rows = images, columns = original + Grad-CAM overlay of each model."""
    n, m = len(images_raw), len(per_model)
    fig, axes = plt.subplots(n, m + 1, figsize=(2.35 * (m + 1), 2.45 * n))
    axes = np.atleast_2d(axes)
    for i, img in enumerate(images_raw):
        big = tf.image.resize(img, (display_size, display_size), method="bilinear").numpy().astype("uint8")
        axes[i, 0].imshow(big)
        axes[i, 0].set_title(f"true: {class_names[per_model[next(iter(per_model))][i]['true']]}", fontsize=9)
        for j, (name, res_list) in enumerate(per_model.items(), start=1):
            res = res_list[i]
            axes[i, j].imshow(overlay(big, upsample(res["heatmap"], display_size)))
            ok = "✓" if res["pred"] == res["true"] else "✗"
            axes[i, j].set_title(f"{name}\n{class_names[res['pred']]} {res['conf']:.2f} {ok}", fontsize=8.5)
        for ax in axes[i]:
            ax.axis("off")
    fig.suptitle("Grad-CAM comparison (bright = regions that increased the predicted class score)",
                 fontsize=12)
    fig.tight_layout()
    return save_fig(fig, path, show)
