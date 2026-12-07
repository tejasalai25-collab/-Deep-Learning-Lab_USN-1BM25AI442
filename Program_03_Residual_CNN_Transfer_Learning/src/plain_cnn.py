"""Plain (non-residual) CNN built from Conv-BN-ReLU blocks.

Layout (default: 3 stages x 2 blocks x 2 convolutions + stem = 13 convolutional layers)::

    input 32x32x3
    stem      Conv3x3(32) - BN - ReLU
    stage 1   [Conv3x3(32) - BN - ReLU] x 2 per block, x blocks   -> MaxPool 2x2  (16x16)
    stage 2   [Conv3x3(64) - BN - ReLU] ...                        -> MaxPool 2x2  (8x8)
    stage 3   [Conv3x3(128) - BN - ReLU] ...                       -> MaxPool 2x2  (4x4)
    Flatten (2048) - Dense(128) - ReLU - Dropout - Dense(10) (logits)

The residual CNN in ``residual_cnn.py`` uses exactly the same convolutions, pooling and head and
differs only by the skip connections, so the comparison isolates the effect of the shortcuts.
"""
from __future__ import annotations

from typing import Sequence, Tuple

from tensorflow import keras
from tensorflow.keras import layers


def conv_bn_relu(x, filters: int, name: str, use_bn: bool = True, relu: bool = True):
    """3x3 convolution -> (batch normalisation) -> (ReLU). Bias is redundant before BN."""
    x = layers.Conv2D(filters, 3, padding="same", use_bias=not use_bn,
                      kernel_initializer="he_normal", name=f"{name}_conv")(x)
    if use_bn:
        x = layers.BatchNormalization(name=f"{name}_bn")(x)
    if relu:
        x = layers.ReLU(name=f"{name}_relu")(x)
    return x


def classifier_head(x, num_classes: int, dense_units: int = 128, dropout: float = 0.3):
    """Shared head: Flatten -> Dense -> ReLU -> Dropout -> Dense (logits)."""
    x = layers.Flatten(name="flatten")(x)
    x = layers.Dense(dense_units, activation="relu", kernel_initializer="he_normal", name="fc")(x)
    x = layers.Dropout(dropout, name="dropout")(x)
    return layers.Dense(num_classes, name="logits")(x)


def build_plain_cnn(input_shape: Tuple[int, int, int] = (32, 32, 3), num_classes: int = 10,
                    widths: Sequence[int] = (32, 64, 128), blocks_per_stage: int = 2,
                    use_bn: bool = True, dense_units: int = 128, dropout: float = 0.3,
                    name: str = "plain_cnn") -> keras.Model:
    inputs = keras.Input(shape=input_shape, name="image")
    x = conv_bn_relu(inputs, widths[0], "stem", use_bn)
    for s, filters in enumerate(widths, start=1):
        for b in range(1, blocks_per_stage + 1):
            x = conv_bn_relu(x, filters, f"stage{s}_block{b}_a", use_bn)
            x = conv_bn_relu(x, filters, f"stage{s}_block{b}_b", use_bn)
        x = layers.Activation("linear", name=f"stage{s}_out")(x)   # named tap for feature maps / Grad-CAM
        x = layers.MaxPooling2D(2, name=f"stage{s}_pool")(x)
    outputs = classifier_head(x, num_classes, dense_units, dropout)
    return keras.Model(inputs, outputs, name=name)


def stage_output_names(n_stages: int = 3):
    """Layer names of the stem activation and of each stage's final activation."""
    return ["stem_relu"] + [f"stage{s}_out" for s in range(1, n_stages + 1)]
