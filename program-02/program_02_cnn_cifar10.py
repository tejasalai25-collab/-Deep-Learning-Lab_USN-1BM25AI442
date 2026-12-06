"""
SELF LEARNING LAB PROGRAM 2 — CONTINUOUS EVALUATION
USN: 1BM25AI442

Topics:
1. Hugging Face Hub, dataset loading, and model cards
2. NumPy convolution and max-pooling
3. Kernel size, stride, and padding
4. CNN classification on CIFAR-10

Install:
    pip install -r requirements.txt

Run:
    python program_02_cnn_cifar10.py

The script uses a manageable CIFAR-10 subset by default.
Set USE_FULL_DATASET = True to use the complete training set.
"""

import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np

# ------------------------------------------------------------
# PART 1: HUGGING FACE HUB, DATASETS, AND MODEL CARDS
# ------------------------------------------------------------
def explore_huggingface():
    print("\n=== PART 1: HUGGING FACE HUB ===")
    try:
        from huggingface_hub import HfApi, hf_hub_download

        api = HfApi()
        print("Hugging Face Hub: a platform for sharing models, datasets,")
        print("and machine-learning demos.")

        print("\nExample public models:")
        for model in api.list_models(search="image classification", limit=3):
            print("-", model.id)

        # A model card is normally the README.md file in a model repository.
        model_id = "google/vit-base-patch16-224"
        print(f"\nReading the model card for: {model_id}")
        card_path = hf_hub_download(repo_id=model_id, filename="README.md")
        with open(card_path, "r", encoding="utf-8") as file:
            card_text = file.read()
        print("\nModel card preview:")
        print(card_text[:1200])
        print("\nA model card documents a model's purpose, intended use,")
        print("training data, evaluation, limitations, and usage.")
    except Exception as exc:
        print("Hugging Face Hub demonstration could not complete:", exc)
        print("Check your internet connection and install huggingface_hub.")

# ------------------------------------------------------------
# PART 2: CONVOLUTION USING NUMPY
# ------------------------------------------------------------
def convolution2d(image, kernel, stride=1, padding=0):
    """Convolve a 2-D image with a 2-D kernel."""
    image = np.asarray(image, dtype=np.float32)
    kernel = np.asarray(kernel, dtype=np.float32)

    if image.ndim != 2 or kernel.ndim != 2:
        raise ValueError("image and kernel must both be 2-D")
    if stride < 1 or padding < 0:
        raise ValueError("stride must be >= 1 and padding must be >= 0")

    padded = np.pad(image, ((padding, padding), (padding, padding)))
    kh, kw = kernel.shape
    out_h = (padded.shape[0] - kh) // stride + 1
    out_w = (padded.shape[1] - kw) // stride + 1
    output = np.zeros((out_h, out_w), dtype=np.float32)

    for row in range(out_h):
        for col in range(out_w):
            r, c = row * stride, col * stride
            region = padded[r:r + kh, c:c + kw]
            output[row, col] = np.sum(region * kernel)
    return output

# ------------------------------------------------------------
# PART 3: MAX-POOLING USING NUMPY
# ------------------------------------------------------------
def max_pool2d(image, pool_size=2, stride=2):
    """Apply max-pooling to a 2-D image."""
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 2:
        raise ValueError("image must be 2-D")
    if pool_size < 1 or stride < 1:
        raise ValueError("pool_size and stride must be >= 1")

    out_h = (image.shape[0] - pool_size) // stride + 1
    out_w = (image.shape[1] - pool_size) // stride + 1
    output = np.zeros((out_h, out_w), dtype=np.float32)

    for row in range(out_h):
        for col in range(out_w):
            r, c = row * stride, col * stride
            region = image[r:r + pool_size, c:c + pool_size]
            output[row, col] = np.max(region)
    return output

def demonstrate_numpy_operations():
    print("\n=== PART 2 & 3: NUMPY CONVOLUTION AND MAX-POOLING ===")
    image = np.array([
        [1, 2, 0, 3, 1],
        [4, 5, 6, 1, 2],
        [0, 1, 2, 4, 3],
        [3, 2, 1, 0, 5],
        [1, 3, 2, 4, 0]
    ], dtype=np.float32)

    kernel = np.array([
        [1, 0, -1],
        [1, 0, -1],
        [1, 0, -1]
    ], dtype=np.float32)

    print("Input image:\n", image)
    print("\nKernel:\n", kernel)
    print("\nConvolution: kernel=3, stride=1, padding=0\n",
          convolution2d(image, kernel, stride=1, padding=0))
    print("\nConvolution: kernel=3, stride=2, padding=1\n",
          convolution2d(image, kernel, stride=2, padding=1))
    print("\nMax-pooling: pool=2, stride=2\n",
          max_pool2d(image, pool_size=2, stride=2))

    print("\nParameter effects:")
    print("- Larger kernel: observes a larger region of the image.")
    print("- Larger stride: moves farther each step and reduces output size.")
    print("- Padding: adds border values; zero padding can preserve more edge information.")
    print("- Max-pooling: keeps the maximum value from each local region.")

# ------------------------------------------------------------
# PART 4: LOAD CIFAR-10 FROM HUGGING FACE DATASETS
# ------------------------------------------------------------
USE_FULL_DATASET = False
TRAIN_LIMIT = 10000
TEST_LIMIT = 2000
EPOCHS = 8
BATCH_SIZE = 64
SEED = 42

def load_cifar10():
    print("\n=== PART 4: LOADING CIFAR-10 ===")
    from datasets import load_dataset

    dataset = load_dataset("uoft-cs/cifar10")
    train_data = dataset["train"]
    test_data = dataset["test"]

    if not USE_FULL_DATASET:
        train_data = train_data.shuffle(seed=SEED).select(
            range(min(TRAIN_LIMIT, len(train_data))))
        test_data = test_data.shuffle(seed=SEED).select(
            range(min(TEST_LIMIT, len(test_data))))

    def convert(split):
        images = np.stack([
            np.asarray(item.convert("RGB"), dtype=np.uint8)
            for item in split["img"]
        ])
        labels = np.asarray(split["label"], dtype=np.int64)
        return images, labels

    x_train, y_train = convert(train_data)
    x_test, y_test = convert(test_data)

    print("Dataset loaded from Hugging Face: uoft-cs/cifar10")
    print("Training images:", x_train.shape)
    print("Test images:", x_test.shape)
    print("Number of classes:", len(np.unique(y_train)))
    return (x_train, y_train), (x_test, y_test)

# ------------------------------------------------------------
# PART 5: BUILD AND TRAIN A BASIC CNN
# ------------------------------------------------------------
def train_cnn():
    import tensorflow as tf
    from tensorflow.keras import layers, models

    tf.keras.utils.set_random_seed(SEED)
    (x_train, y_train), (x_test, y_test) = load_cifar10()

    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    class_names = [
        "airplane", "automobile", "bird", "cat", "deer",
        "dog", "frog", "horse", "ship", "truck"
    ]

    model = models.Sequential([
        layers.Input(shape=(32, 32, 3)),
        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(10, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    print("\n=== CNN MODEL SUMMARY ===")
    model.summary()

    print("\n=== TRAINING CNN ON CIFAR-10 ===")
    history = model.fit(
        x_train, y_train,
        validation_split=0.2,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=1
    )

    print("\n=== TEST EVALUATION ===")
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_accuracy * 100:.2f}%")

    probabilities = model.predict(x_test[:10], verbose=0)
    predictions = np.argmax(probabilities, axis=1)
    print("\nSample predictions:")
    for i, predicted in enumerate(predictions):
        print(
            f"Image {i + 1}: predicted={class_names[predicted]}, "
            f"actual={class_names[y_test[i]]}"
        )

    model.save("cifar10_cnn.keras")
    print("\nSaved trained model as cifar10_cnn.keras")

    try:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(8, 4))
        plt.plot(history.history["accuracy"], label="Training accuracy")
        plt.plot(history.history["val_accuracy"], label="Validation accuracy")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.title("CNN training on CIFAR-10")
        plt.legend()
        plt.tight_layout()
        plt.savefig("training_accuracy.png")
        print("Saved training plot as training_accuracy.png")
    except ImportError:
        print("Install matplotlib to save the training accuracy plot.")

if __name__ == "__main__":
    demonstrate_numpy_operations()
    explore_huggingface()
    train_cnn()
