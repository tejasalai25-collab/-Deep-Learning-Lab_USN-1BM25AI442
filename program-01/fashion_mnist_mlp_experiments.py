"""
Fashion-MNIST MLP experiments
USN: 1BM25AI442

Run:
    pip install -r requirements.txt
    python fashion_mnist_mlp_experiments.py

The script uses a fixed subset and a common train/validation split.
It reports measured results in results.csv. Runtime can be reduced by
lowering TRAIN_LIMIT, TEST_LIMIT, or EPOCHS.
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import random
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers

SEED = 42
TRAIN_LIMIT = 12000
TEST_LIMIT = 2000
EPOCHS = 8
BATCH_SIZE = 64

random.seed(SEED)
np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)

# Load and normalize Fashion-MNIST.
(x_all, y_all), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
x_all = x_all[:TRAIN_LIMIT].astype("float32") / 255.0
y_all = y_all[:TRAIN_LIMIT]
x_test = x_test[:TEST_LIMIT].astype("float32") / 255.0
y_test = y_test[:TEST_LIMIT]

# Fixed 80/20 train/validation split.
rng = np.random.default_rng(SEED)
indices = rng.permutation(len(x_all))
split = int(0.8 * len(indices))
train_idx, val_idx = indices[:split], indices[split:]
x_train_img, y_train = x_all[train_idx], y_all[train_idx]
x_val_img, y_val = x_all[val_idx], y_all[val_idx]

x_train = x_train_img.reshape(-1, 784)
x_val = x_val_img.reshape(-1, 784)
x_test_flat = x_test.reshape(-1, 784)

class_names = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]

def make_plain_mlp(dropout_rate=0.0, l2_value=0.0):
    reg = regularizers.l2(l2_value) if l2_value else None
    inputs = layers.Input(shape=(784,))
    x = layers.Dense(256, activation="relu",
                     kernel_regularizer=reg)(inputs)
    if dropout_rate:
        x = layers.Dropout(dropout_rate)(x)
    x = layers.Dense(128, activation="relu",
                     kernel_regularizer=reg)(x)
    outputs = layers.Dense(10, activation="softmax")(x)
    return models.Model(inputs, outputs, name="plain_mlp")

def make_residual_mlp():
    inputs = layers.Input(shape=(784,))
    x = layers.Dense(256, activation="relu")(inputs)
    shortcut = x
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dense(256)(x)
    x = layers.Add()([x, shortcut])
    x = layers.Activation("relu")(x)
    x = layers.Dense(128, activation="relu")(x)
    outputs = layers.Dense(10, activation="softmax")(x)
    return models.Model(inputs, outputs, name="residual_mlp")

def compile_model(model, optimizer):
    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

def fit_and_record(name, model, optimizer, epochs=EPOCHS,
                   batch_size=BATCH_SIZE, callbacks=None,
                   train_images=None, use_augmentation=False):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)
    if use_augmentation:
        # Augmentation is placed inside the model and is active only at training.
        inputs = layers.Input(shape=(28, 28))
        aug = tf.keras.Sequential([
            layers.RandomRotation(0.05),
            layers.RandomTranslation(0.05, 0.05)
        ])
        z = aug(inputs)
        z = layers.Flatten()(z)
        z = layers.Dense(256, activation="relu")(z)
        z = layers.Dense(128, activation="relu")(z)
        outputs = layers.Dense(10, activation="softmax")(z)
        model = models.Model(inputs, outputs, name="augmented_mlp")
        xtr, xva, xte = x_train_img, x_val_img, x_test
    else:
        xtr, xva, xte = x_train, x_val, x_test_flat

    compile_model(model, optimizer)
    history = model.fit(
        xtr, y_train, validation_data=(xva, y_val),
        epochs=epochs, batch_size=batch_size, verbose=0,
        callbacks=callbacks or []
    )
    test_loss, test_acc = model.evaluate(xte, y_test, verbose=0)
    best_val = max(history.history["val_accuracy"])
    result = {
        "experiment": name,
        "epochs_run": len(history.history["loss"]),
        "best_val_accuracy": float(best_val),
        "final_val_loss": float(history.history["val_loss"][-1]),
        "test_accuracy": float(test_acc),
        "test_loss": float(test_loss)
    }
    print(f"{name:30s} val_acc={best_val:.4f} test_acc={test_acc:.4f}")
    return result, history

results = []

print("\n1) Gradient descent batch-size demonstration")
# Batch, stochastic, and mini-batch differ by samples per parameter update.
for label, batch in [
    ("Batch GD", len(x_train)),
    ("Stochastic GD", 1),
    ("Mini-batch GD", 64)
]:
    model = make_plain_mlp()
    result, _ = fit_and_record(
        label, model,
        tf.keras.optimizers.SGD(learning_rate=0.01),
        epochs=3, batch_size=batch
    )
    results.append(result)

print("\n2) Momentum-based and adaptive optimizers")
optimizer_factories = {
    "SGD": lambda: tf.keras.optimizers.SGD(learning_rate=0.01),
    "SGD Momentum": lambda: tf.keras.optimizers.SGD(
        learning_rate=0.01, momentum=0.9),
    "Adam": lambda: tf.keras.optimizers.Adam(learning_rate=0.001),
    "RMSprop": lambda: tf.keras.optimizers.RMSprop(learning_rate=0.001),
    "AdamW": lambda: tf.keras.optimizers.AdamW(
        learning_rate=0.001, weight_decay=1e-4)
}
for name, factory in optimizer_factories.items():
    result, _ = fit_and_record(
        name, make_plain_mlp(), factory()
    )
    results.append(result)

print("\n3) Constant vs scheduled learning rate")
constant_result, _ = fit_and_record(
    "Adam constant LR", make_plain_mlp(),
    tf.keras.optimizers.Adam(learning_rate=0.001)
)
results.append(constant_result)

schedule = tf.keras.optimizers.schedules.ExponentialDecay(
    initial_learning_rate=0.001,
    decay_steps=max(1, (len(x_train) // BATCH_SIZE) * 2),
    decay_rate=0.8,
    staircase=True
)
scheduled_result, _ = fit_and_record(
    "Adam scheduled LR", make_plain_mlp(),
    tf.keras.optimizers.Adam(learning_rate=schedule)
)
results.append(scheduled_result)

print("\n4) Overfitting and regularization")
for name, model in [
    ("No regularization", make_plain_mlp()),
    ("Dropout 0.3", make_plain_mlp(dropout_rate=0.3)),
    ("L2 1e-4", make_plain_mlp(l2_value=1e-4)),
    ("Dropout + L2", make_plain_mlp(dropout_rate=0.3, l2_value=1e-4))
]:
    result, _ = fit_and_record(
        name, model, tf.keras.optimizers.Adam(learning_rate=0.001)
    )
    results.append(result)

print("\n5) Data augmentation")
aug_result, _ = fit_and_record(
    "Data augmentation", make_plain_mlp(),
    tf.keras.optimizers.Adam(learning_rate=0.001),
    use_augmentation=True
)
results.append(aug_result)

print("\n6) Early stopping")
early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss", patience=3, restore_best_weights=True
)
early_result, _ = fit_and_record(
    "Early stopping", make_plain_mlp(),
    tf.keras.optimizers.Adam(learning_rate=0.001),
    epochs=30, callbacks=[early_stop]
)
results.append(early_result)

print("\n7) Plain vs residual MLP (same data, optimizer, epochs, batch size)")
for name, model in [
    ("Plain MLP", make_plain_mlp()),
    ("Residual MLP", make_residual_mlp())
]:
    result, _ = fit_and_record(
        name, model, tf.keras.optimizers.Adam(learning_rate=0.001)
    )
    results.append(result)

df = pd.DataFrame(results)
import os
os.makedirs("program-01", exist_ok=True)
df.to_csv("program-01/results.csv", index=False)

# Plot the measured test accuracy for all experiments.
import matplotlib.pyplot as plt
plt.figure(figsize=(14, 6))
plt.bar(df["experiment"], df["test_accuracy"])
plt.xticks(rotation=75, ha="right")
plt.ylabel("Test accuracy")
plt.title("Fashion-MNIST MLP experiment comparison")
plt.tight_layout()
plt.savefig("program-01/experiment_comparison.png", dpi=150)
plt.close()

print("\\nAll experiments complete. Results saved to program-01/results.csv")
print("Comparison graph saved to program-01/experiment_comparison.png")
print(df.to_string(index=False))
