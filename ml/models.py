"""
Model definitions for HealthVision AI (Sarcina 4-5).

- `build_baseline_cnn`: small CNN trained from scratch (E1, baseline).
- `build_transfer_model`: MobileNetV2 (ImageNet weights) frozen + new head
  with 101 classes (E2, Transfer Learning).
- `compile_model`: shared Adam / label-smoothing setup.
- `prepare_fine_tuning`: unfreeze the top layers of MobileNetV2 (E3).
"""

from __future__ import annotations

from ml.config import (
    DROPOUT,
    IMG_SHAPE,
    LABEL_SMOOTHING,
    LR_BASELINE,
    LR_FINETUNE,
    LR_HEAD,
    NUM_CLASSES,
)


def _keras():
    import tensorflow as tf

    return tf


def build_baseline_cnn(num_classes: int = NUM_CLASSES, input_shape=IMG_SHAPE, learning_rate: float = LR_BASELINE):
    """E1: a simple 4-block CNN trained from scratch (baseline to compare against)."""
    tf = _keras()
    layers = tf.keras.layers
    inputs = tf.keras.Input(shape=input_shape)
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0)(inputs)  # same [-1, 1] scale as MobileNetV2
    for filters in (32, 64, 128, 256):
        x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs, name="baseline_cnn")
    return compile_model(model, learning_rate)


def build_transfer_model(num_classes: int = NUM_CLASSES, input_shape=IMG_SHAPE, learning_rate: float = LR_HEAD):
    """E2: ImageNet MobileNetV2 (frozen) + a new 101-class classification head."""
    tf = _keras()
    layers = tf.keras.layers
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=input_shape)
    # MobileNetV2 expects pixels in [-1, 1]; the tf.data pipeline already applies preprocess_input.
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(DROPOUT)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(DROPOUT)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="food101_predictions")(x)
    model = tf.keras.Model(inputs, outputs, name="mobilenetv2_transfer")
    return compile_model(model, learning_rate)


def compile_model(model, learning_rate: float):
    """Compile with Adam, categorical crossentropy (label smoothing) and accuracy."""
    tf = _keras()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=LABEL_SMOOTHING),
        metrics=["accuracy"],
    )
    return model


def prepare_fine_tuning(model, fine_tune_at: int, learning_rate: float = LR_FINETUNE):
    """
    E3: unfreeze MobileNetV2 layers from `fine_tune_at` upward and recompile
    with a much smaller learning rate. BatchNormalization layers stay frozen
    (standard practice for fine-tuning with small batches).
    """
    base_model = _find_base_model(model)
    base_model.trainable = True
    for i, layer in enumerate(base_model.layers):
        if i < fine_tune_at:
            layer.trainable = False
        elif isinstance(layer, _keras().keras.layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True
    return compile_model(model, learning_rate)


def _find_base_model(model):
    for layer in model.layers:
        if layer.name.startswith("mobilenetv2"):
            return layer
    raise ValueError("MobileNetV2 base model not found inside the transfer model.")


def count_trainable_params(model) -> dict:
    trainable = int(sum(_numel(w) for w in model.trainable_weights))
    frozen = int(sum(_numel(w) for w in model.non_trainable_weights))
    return {"trainable": trainable, "frozen": frozen, "total": trainable + frozen}


def _numel(tensor) -> int:
    n = 1
    for d in tensor.shape:
        n *= int(d)
    return n
