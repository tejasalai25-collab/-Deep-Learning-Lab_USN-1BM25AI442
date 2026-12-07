"""CIFAR-10 loading, reproducible stratified subsets, augmentation and tf.data pipelines.

Splits
------
* train and validation subsets are drawn (disjointly) from the official 50,000 training images;
* the test subset is drawn from the official 10,000 test images, so test images can never leak
  into training or model selection.

All sampling is stratified (equal class proportions) and uses a fixed seed.
"""
from __future__ import annotations

import os
from typing import Callable, Dict, Optional, Tuple

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow import keras

CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]
NUM_CLASSES = len(CLASS_NAMES)
SEED = 42

# Run configurations. "demo" is the configuration whose results are reported.
CONFIGS: Dict[str, Dict] = {
    "smoke": dict(n_train=1000, n_val=200, n_test=200, batch_size=64,
                  cnn_epochs=2, patience=2, cnn_lr=1e-3,
                  tl_img_size=96, tl_frozen_epochs=1, tl_frozen_lr=1e-3,
                  tl_finetune_epochs=1, tl_finetune_lr=1e-5, tl_finetune_from="block_13_expand",
                  run_ablations=True, run_depth_study=True, deep_blocks=3),
    "demo": dict(n_train=10000, n_val=2000, n_test=2000, batch_size=64,
                 cnn_epochs=40, patience=8, cnn_lr=1e-3,
                 tl_img_size=128, tl_frozen_epochs=15, tl_frozen_lr=1e-3,
                 tl_finetune_epochs=15, tl_finetune_lr=1e-5, tl_finetune_from="block_13_expand",
                 run_ablations=True, run_depth_study=True, deep_blocks=4),
    "full": dict(n_train=45000, n_val=5000, n_test=10000, batch_size=128,
                 cnn_epochs=80, patience=12, cnn_lr=1e-3,
                 tl_img_size=160, tl_frozen_epochs=20, tl_frozen_lr=1e-3,
                 tl_finetune_epochs=20, tl_finetune_lr=1e-5, tl_finetune_from="block_13_expand",
                 run_ablations=True, run_depth_study=True, deep_blocks=4),
}


def get_run_mode(default: str = "demo") -> str:
    mode = os.environ.get("DL_RUN_MODE", default).strip().lower()
    if mode not in CONFIGS:
        raise ValueError(f"DL_RUN_MODE must be one of {list(CONFIGS)}, got {mode!r}")
    return mode


def load_cifar10() -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
    """Official CIFAR-10 train/test arrays (uint8 images, int labels). Downloaded once (~170 MB)."""
    (x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()
    return (x_train, y_train.reshape(-1).astype("int64")), (x_test, y_test.reshape(-1).astype("int64"))


def make_subsets(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, y_test: np.ndarray,
                 n_train: int, n_val: int, n_test: int, seed: int = SEED) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Stratified, disjoint train/validation subsets from the official training set and a
    stratified test subset from the official test set."""
    if n_train + n_val > len(x_train):
        raise ValueError("n_train + n_val exceeds the size of the official training set")
    idx = np.arange(len(x_train))
    tr_idx, rest = train_test_split(idx, train_size=n_train, stratify=y_train, random_state=seed)
    va_idx, _ = train_test_split(rest, train_size=n_val, stratify=y_train[rest], random_state=seed)
    if n_test < len(x_test):
        te_idx, _ = train_test_split(np.arange(len(x_test)), train_size=n_test, stratify=y_test,
                                     random_state=seed)
    else:
        te_idx = np.arange(len(x_test))
    assert not set(tr_idx) & set(va_idx), "train/validation overlap"
    return {"train": (x_train[tr_idx], y_train[tr_idx]),
            "val": (x_train[va_idx], y_train[va_idx]),
            "test": (x_test[te_idx], y_test[te_idx])}


def channel_stats(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Per-channel mean / std of uint8 images scaled to [0, 1] (computed on training data only)."""
    xf = x.astype("float32") / 255.0
    return xf.mean(axis=(0, 1, 2)), xf.std(axis=(0, 1, 2))


def build_augmentation(seed: int = SEED) -> keras.Sequential:
    """Random flip / rotation / translation / zoom. Keras preprocessing layers are only active
    when called with training=True; the pipeline below calls them on the training set only."""
    return keras.Sequential([
        keras.layers.RandomFlip("horizontal", seed=seed),
        keras.layers.RandomRotation(0.05, fill_mode="reflect", seed=seed + 1),          # ±18°
        keras.layers.RandomTranslation(0.1, 0.1, fill_mode="reflect", seed=seed + 2),   # ±3 px
        keras.layers.RandomZoom(0.1, fill_mode="reflect", seed=seed + 3),               # ±10 %
    ], name="augmentation")


def standardize_fn(mean: np.ndarray, std: np.ndarray) -> Callable[[tf.Tensor], tf.Tensor]:
    """Preprocessing for the custom CNNs: [0, 255] -> per-channel standardised values."""
    m = tf.constant(mean, tf.float32)
    s = tf.constant(std, tf.float32)
    return lambda x: (x / 255.0 - m) / s


def mobilenet_preprocess_fn(img_size: int) -> Callable[[tf.Tensor], tf.Tensor]:
    """Preprocessing for MobileNetV2: resize 32x32 -> img_size and scale [0, 255] -> [-1, 1]."""
    def fn(x):
        x = tf.image.resize(x, (img_size, img_size), method="bilinear")
        return keras.applications.mobilenet_v2.preprocess_input(x)
    return fn


def make_dataset(x: np.ndarray, y: np.ndarray, batch_size: int, preprocess: Callable,
                 training: bool = False, augment: Optional[keras.Sequential] = None,
                 seed: int = SEED) -> tf.data.Dataset:
    """tf.data pipeline: (shuffle) -> batch -> (augment, training only) -> preprocess -> prefetch."""
    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if training:
        ds = ds.shuffle(len(x), seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size)
    ds = ds.map(lambda a, b: (tf.cast(a, tf.float32), b), num_parallel_calls=tf.data.AUTOTUNE)
    if training and augment is not None:
        ds = ds.map(lambda a, b: (augment(a, training=True), b), num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.map(lambda a, b: (preprocess(a), b), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def class_counts(y: np.ndarray) -> np.ndarray:
    return np.bincount(y, minlength=NUM_CLASSES)
