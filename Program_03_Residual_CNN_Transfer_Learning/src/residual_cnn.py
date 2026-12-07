"""Residual CNN (Keras Functional API) with genuine skip connections.

Residual block (He et al., 2016)::

        x ───────────────────────────────┐ shortcut (identity, or 1x1 Conv + BN projection
        │                                 │            when the number of channels changes)
    Conv3x3 - BN - ReLU                   │
    Conv3x3 - BN                          │
        └──────────────── Add ◄───────────┘
                           │
                          ReLU

The network uses the same stem, stages, pooling and classification head as ``plain_cnn.py``,
so the only architectural difference is the shortcut path (plus the 1x1 projections that
are needed where the channel count changes, i.e. at the first block of stages 2 and 3).
"""
from __future__ import annotations

from typing import Sequence, Tuple

from tensorflow import keras
from tensorflow.keras import layers

from .plain_cnn import classifier_head, conv_bn_relu


def residual_block(x, filters: int, name: str, use_bn: bool = True):
    """Two 3x3 convolutions with an identity or projection shortcut."""
    in_channels = x.shape[-1]
    shortcut = x
    if in_channels != filters:
        # Projection shortcut: a 1x1 convolution maps the input to the new channel count so the
        # two tensors have identical shapes and can be added element-wise.
        shortcut = layers.Conv2D(filters, 1, padding="same", use_bias=not use_bn,
                                 kernel_initializer="he_normal", name=f"{name}_proj_conv")(x)
        if use_bn:
            shortcut = layers.BatchNormalization(name=f"{name}_proj_bn")(shortcut)

    y = conv_bn_relu(x, filters, f"{name}_a", use_bn)
    y = conv_bn_relu(y, filters, f"{name}_b", use_bn, relu=False)   # ReLU comes after the addition

    if tuple(shortcut.shape[1:]) != tuple(y.shape[1:]):
        raise ValueError(f"{name}: shortcut shape {shortcut.shape} does not match residual "
                         f"branch shape {y.shape}")
    out = layers.Add(name=f"{name}_add")([shortcut, y])
    return layers.ReLU(name=f"{name}_out")(out)


def build_residual_cnn(input_shape: Tuple[int, int, int] = (32, 32, 3), num_classes: int = 10,
                       widths: Sequence[int] = (32, 64, 128), blocks_per_stage: int = 2,
                       use_bn: bool = True, dense_units: int = 128, dropout: float = 0.3,
                       name: str = "residual_cnn") -> keras.Model:
    inputs = keras.Input(shape=input_shape, name="image")
    x = conv_bn_relu(inputs, widths[0], "stem", use_bn)
    for s, filters in enumerate(widths, start=1):
        for b in range(1, blocks_per_stage + 1):
            x = residual_block(x, filters, f"stage{s}_block{b}", use_bn)
        x = layers.Activation("linear", name=f"stage{s}_out")(x)
        x = layers.MaxPooling2D(2, name=f"stage{s}_pool")(x)
    outputs = classifier_head(x, num_classes, dense_units, dropout)
    return keras.Model(inputs, outputs, name=name)


def count_skip_connections(model: keras.Model) -> dict:
    """Number of identity and projection shortcuts (a check that the skips really exist)."""
    adds = [l for l in model.layers if isinstance(l, layers.Add)]
    proj = [l for l in model.layers if l.name.endswith("_proj_conv")]
    return {"residual_additions": len(adds), "projection_shortcuts": len(proj),
            "identity_shortcuts": len(adds) - len(proj)}
