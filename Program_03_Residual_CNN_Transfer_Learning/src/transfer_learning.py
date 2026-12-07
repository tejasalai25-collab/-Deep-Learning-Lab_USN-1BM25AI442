"""MobileNetV2 (ImageNet) transfer learning: frozen feature extraction and partial fine-tuning.

Model::

    input (img_size x img_size x 3, already scaled to [-1, 1] by mobilenet_v2.preprocess_input)
    MobileNetV2 backbone, include_top=False   (called with training=False -> BN in inference mode)
    GlobalAveragePooling2D - Dropout(0.2) - Dense(10) (logits)

Stage A (feature extraction): the whole backbone is frozen; only the new head is trained.
Stage B (partial fine-tuning): starting from the stage-A model, the layers from
``finetune_from`` (default: ``block_13_expand``, i.e. the last four inverted-residual blocks and
the final 1x1 convolution) are unfrozen, BatchNormalization layers stay frozen, the model is
recompiled and trained with a much lower learning rate.
"""
from __future__ import annotations

from typing import Dict, Tuple

from tensorflow import keras
from tensorflow.keras import layers

LAST_CONV_LAYER = "out_relu"   # final activation of MobileNetV2 (used for Grad-CAM)


def build_mobilenetv2_classifier(img_size: int = 128, num_classes: int = 10, dropout: float = 0.2,
                                 weights: str = "imagenet") -> Tuple[keras.Model, keras.Model]:
    base = keras.applications.MobileNetV2(input_shape=(img_size, img_size, 3), include_top=False,
                                          weights=weights)
    base.trainable = False      # stage A: freeze every backbone layer

    inputs = keras.Input(shape=(img_size, img_size, 3), name="image")
    # training=False keeps the BatchNormalization layers in inference mode (moving statistics are
    # used and not updated), also later when part of the backbone is unfrozen for fine-tuning.
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(dropout, name="dropout")(x)
    outputs = layers.Dense(num_classes, name="logits")(x)
    return keras.Model(inputs, outputs, name="mobilenetv2_transfer"), base


def unfreeze_top_layers(base: keras.Model, finetune_from: str = "block_13_expand") -> Dict[str, int]:
    """Unfreeze the backbone from layer ``finetune_from`` onwards, keeping earlier layers and all
    BatchNormalization layers frozen. The caller must recompile the model afterwards."""
    names = [l.name for l in base.layers]
    if finetune_from not in names:
        raise ValueError(f"{finetune_from!r} is not a layer of the backbone")
    start = names.index(finetune_from)
    base.trainable = True              # makes every sub-layer trainable ...
    n_unfrozen = 0
    for i, layer in enumerate(base.layers):
        if i < start or isinstance(layer, layers.BatchNormalization):
            layer.trainable = False    # ... then re-freeze early layers and all BN layers
        elif layer.weights:
            n_unfrozen += 1
    return {"backbone_layers": len(base.layers), "first_unfrozen_index": start,
            "unfrozen_layers_with_weights": n_unfrozen}
