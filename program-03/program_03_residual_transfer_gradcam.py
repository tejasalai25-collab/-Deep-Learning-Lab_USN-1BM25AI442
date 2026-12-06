"""
PROGRAM 3: Residual CNNs, augmentation, transfer learning and Grad-CAM
USN: 1BM25AI442
Install: pip install -r requirements.txt
Run: python program-03/program_03_residual_transfer_gradcam.py
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

SEED = 42
N_TRAIN, N_TEST, EPOCHS = 10000, 2000, 5
tf.keras.utils.set_random_seed(SEED)
CLASS_NAMES = ["airplane","automobile","bird","cat","deer","dog","frog","horse","ship","truck"]

def load_data():
    (x, y), (xt, yt) = tf.keras.datasets.cifar10.load_data()
    x, xt = x[:N_TRAIN].astype("float32") / 255., xt[:N_TEST].astype("float32") / 255.
    y, yt = y[:N_TRAIN].ravel(), yt[:N_TEST].ravel()
    return (x, y), (xt, yt)

def residual_block(x, filters, stride=1):
    shortcut = x
    y = layers.Conv2D(filters, 3, strides=stride, padding="same", use_bias=False)(x)
    y = layers.BatchNormalization()(y)
    y = layers.ReLU()(y)
    y = layers.Conv2D(filters, 3, padding="same", use_bias=False)(y)
    y = layers.BatchNormalization()(y)
    if stride != 1 or int(shortcut.shape[-1]) != filters:
        shortcut = layers.Conv2D(filters, 1, strides=stride, padding="same", use_bias=False)(shortcut)
        shortcut = layers.BatchNormalization()(shortcut)
    return layers.ReLU()(layers.Add()([y, shortcut]))

def make_cnn(residual=False, augment=False):
    inp = layers.Input((32,32,3))
    x = inp
    if augment:
        x = layers.RandomFlip("horizontal")(x)
        x = layers.RandomRotation(0.08)(x)
        x = layers.RandomZoom(0.1)(x)
    if residual:
        x = layers.Conv2D(32, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = residual_block(x, 32)
        x = residual_block(x, 64, 2)
        x = residual_block(x, 128, 2)
    else:
        for filters in [32,64,128]:
            x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
            x = layers.BatchNormalization()(x)
            x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    out = layers.Dense(10, activation="softmax")(x)
    return models.Model(inp, out, name="residual_cnn" if residual else "plain_cnn")

def train_and_evaluate(model, x, y, xt, yt, name):
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(x, y, validation_split=0.2, epochs=EPOCHS, batch_size=64, verbose=1)
    loss, acc = model.evaluate(xt, yt, verbose=0)
    print(f"{name}: test accuracy={acc:.4f}, loss={loss:.4f}")
    return acc

def transfer_experiments(x, y, xt, yt):
    # MobileNetV2 is lightweight and pretrained on ImageNet.
    def prepare(images, labels):
        resized = tf.image.resize(images, (96,96))
        return tf.keras.applications.mobilenet_v2.preprocess_input(resized * 255.0), labels

    train_ds = tf.data.Dataset.from_tensor_slices((x, y)).shuffle(3000, seed=SEED).batch(64).map(prepare).prefetch(tf.data.AUTOTUNE)
    val_n = max(1, len(x)//5)
    # A deterministic held-out validation set is used for early stopping.
    base = tf.keras.applications.MobileNetV2(include_top=False, weights="imagenet", input_shape=(96,96,3))
    base.trainable = False
    inp = layers.Input((32,32,3))
    z = layers.Lambda(lambda a: tf.image.resize(a, (96,96)) * 255.0)(inp)
    z = layers.Lambda(tf.keras.applications.mobilenet_v2.preprocess_input)(z)
    # Keep the final convolutional feature map connected to the parent graph
    # so Grad-CAM can compute gradients through the complete model.
    base_with_activations = models.Model(
        base.input,
        [base.get_layer("out_relu").output, base.output],
        name="mobilenet_features"
    )
    conv_features, z = base_with_activations(z, training=False)
    z = layers.GlobalAveragePooling2D()(z)
    out = layers.Dense(10, activation="softmax")(z)
    frozen = models.Model(inp, out, name="mobilenet_frozen")
    frozen.grad_cam_model = models.Model(
        inp, [conv_features, out], name="mobilenet_gradcam"
    )
    frozen.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    frozen.fit(x, y, validation_split=0.2, epochs=EPOCHS, batch_size=64, verbose=1)
    print("Frozen feature extractor test:", frozen.evaluate(xt, yt, verbose=0))

    # Fine-tune only the last 20 backbone layers.
    base.trainable = True
    for layer in base.layers[:-20]:
        layer.trainable = False
    frozen.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
                   loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    frozen.fit(x, y, validation_split=0.2, epochs=3, batch_size=64, verbose=1)
    print("Partial fine-tuning test:", frozen.evaluate(xt, yt, verbose=0))
    return frozen

def show_feature_maps(model, image):
    conv_layer = next(layer for layer in model.layers if isinstance(layer, layers.Conv2D))
    feature_model = models.Model(model.input, conv_layer.output)
    maps = feature_model.predict(image[None, ...], verbose=0)[0]
    import matplotlib.pyplot as plt
    count = min(16, maps.shape[-1])
    fig, axes = plt.subplots(4,4, figsize=(8,8))
    for i, ax in enumerate(axes.flat):
        ax.imshow(maps[:,:,i], cmap="viridis")
        ax.axis("off")
    plt.suptitle("Feature maps from first convolution")
    plt.tight_layout()
    plt.savefig("program-03/feature_maps.png")
    plt.close()

def grad_cam(model, image, layer_name=None):
    import matplotlib.pyplot as plt
    convs = [l for l in model.layers if isinstance(l, layers.Conv2D)]
    if convs:
        target = model.get_layer(layer_name) if layer_name else convs[-1]
        activation_output = target.output
    else:
        # For a transfer model, use the output feature tensor of the nested backbone.
        nested = next((l for l in model.layers if isinstance(l, tf.keras.Model)), None)
        if nested is None:
            print("No convolutional feature layer available for Grad-CAM.")
            return
        activation_output = nested.output
    grad_model = getattr(model, "grad_cam_model", None)
    if grad_model is None:
        grad_model = tf.keras.models.Model(model.inputs, [activation_output, model.output])
    img = tf.convert_to_tensor(image[None, ...])
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(img)
        class_id = tf.argmax(preds[0])
        score = preds[:, class_id]
    grads = tape.gradient(score, conv_out)
    weights = tf.reduce_mean(grads, axis=(0,1,2))
    heatmap = tf.reduce_sum(conv_out[0] * weights, axis=-1)
    heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)
    heatmap = tf.image.resize(heatmap[...,None], (32,32)).numpy().squeeze()
    plt.figure(figsize=(8,3))
    plt.subplot(1,2,1); plt.imshow(image); plt.title("Input"); plt.axis("off")
    plt.subplot(1,2,2); plt.imshow(image); plt.imshow(heatmap, cmap="jet", alpha=.45); plt.title("Grad-CAM"); plt.axis("off")
    plt.tight_layout(); plt.savefig("program-03/grad_cam.png"); plt.close()
    print("Grad-CAM class:", CLASS_NAMES[int(class_id)])

if __name__ == "__main__":
    import os
    os.makedirs("program-03", exist_ok=True)
    (x,y),(xt,yt)=load_data()
    plain=make_cnn(False, False)
    residual=make_cnn(True, True)
    print("Plain CNN")
    train_and_evaluate(plain,x,y,xt,yt,"Plain CNN")
    print("Residual CNN with augmentation and batch normalization")
    train_and_evaluate(residual,x,y,xt,yt,"Residual CNN")
    transfer=transfer_experiments(x,y,xt,yt)
    show_feature_maps(plain,xt[0])
    grad_cam(plain,xt[0])
    grad_cam(transfer,xt[0])
