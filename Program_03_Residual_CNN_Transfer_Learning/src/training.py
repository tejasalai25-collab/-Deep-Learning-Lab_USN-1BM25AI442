"""Reproducibility, GPU set-up, compilation and training with early stopping / checkpointing."""
from __future__ import annotations

import os
import platform
import random
import time
from typing import Dict, Optional

import numpy as np
import tensorflow as tf
from tensorflow import keras


def set_global_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Seed Python, NumPy and TensorFlow; optionally request deterministic GPU kernels."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    keras.utils.set_random_seed(seed)
    if deterministic:
        try:
            tf.config.experimental.enable_op_determinism()
        except Exception as exc:  # pragma: no cover - depends on TF build
            print(f"[warn] op determinism not available: {exc}")


def configure_gpu() -> str:
    """Enable memory growth so TensorFlow does not reserve the whole GPU; return a device label."""
    gpus = tf.config.list_physical_devices("GPU")
    for g in gpus:
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except RuntimeError:
            pass  # already initialised
    if gpus:
        details = tf.config.experimental.get_device_details(gpus[0])
        return f"GPU: {details.get('device_name', gpus[0].name)}"
    return "CPU only"


def environment_summary() -> Dict[str, str]:
    return {"python": platform.python_version(), "tensorflow": tf.__version__,
            "keras": keras.__version__, "numpy": np.__version__, "device": configure_gpu()}


def count_params(model: keras.Model) -> Dict[str, int]:
    trainable = int(sum(np.prod(w.shape) for w in model.trainable_weights))
    non_trainable = int(sum(np.prod(w.shape) for w in model.non_trainable_weights))
    return {"trainable_params": trainable, "non_trainable_params": non_trainable,
            "total_params": trainable + non_trainable}


def compile_model(model: keras.Model, lr: float) -> keras.Model:
    """Adam + sparse categorical cross-entropy on logits."""
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr),
                  loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=[keras.metrics.SparseCategoricalAccuracy(name="accuracy")])
    return model


def train_model(model: keras.Model, train_ds: tf.data.Dataset, val_ds: tf.data.Dataset,
                epochs: int, patience: int, checkpoint_path: Optional[str] = None,
                reduce_lr: bool = True, initial_epoch: int = 0, verbose: int = 2) -> Dict:
    """Fit with EarlyStopping on validation accuracy (best weights restored), optional
    ReduceLROnPlateau and ModelCheckpoint. Returns the history, best epoch and wall-clock time."""
    callbacks = [keras.callbacks.EarlyStopping(monitor="val_accuracy", mode="max", patience=patience,
                                               restore_best_weights=True, verbose=0)]
    if reduce_lr:
        callbacks.append(keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                                           patience=max(2, patience // 2),
                                                           min_lr=1e-6, verbose=0))
    if checkpoint_path:
        os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
        callbacks.append(keras.callbacks.ModelCheckpoint(checkpoint_path, monitor="val_accuracy",
                                                         mode="max", save_best_only=True, verbose=0))
    t0 = time.perf_counter()
    hist = model.fit(train_ds, validation_data=val_ds, epochs=initial_epoch + epochs,
                     initial_epoch=initial_epoch, callbacks=callbacks, verbose=verbose)
    elapsed = time.perf_counter() - t0
    h = {k: [float(v) for v in vals] for k, vals in hist.history.items()}
    best = int(np.argmax(h["val_accuracy"]))
    return {"history": h, "epochs_run": len(h["loss"]), "best_epoch": initial_epoch + best + 1,
            "best_val_accuracy": h["val_accuracy"][best], "train_time_s": elapsed}
