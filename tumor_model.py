"""Model, preprocessing and Grad-CAM shared by train.py and app.py.

The classifier is a VGG19 backbone (ImageNet weights) with its last
convolutional block fine-tuned and a small classification head on top.
Blocks 1-4 stay exactly at their ImageNet values, so models/ stores only
the layers training changed (block5 + head); the rest is loaded from
Keras' standard VGG19 ImageNet weights (downloaded once, then cached).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

IMG_SIZE = 240
CLASSES = ("No tumor", "Tumor")
WEIGHTS_PATH = Path(__file__).parent / "models" / "vgg19_brain_tumor_finetuned.npz"
LAST_CONV = "block5_conv4"


def crop_brain(image_bgr: np.ndarray) -> np.ndarray:
    """Crop the scan to the brain's bounding box (drops the black border).

    Same idea as the notebook: blur, threshold, take the largest contour
    and cut out its extreme points. Falls back to the full image.
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.threshold(gray, 45, 255, cv2.THRESH_BINARY)[1]
    thresh = cv2.erode(thresh, None, iterations=2)
    thresh = cv2.dilate(thresh, None, iterations=2)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return image_bgr
    c = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)
    if w < 20 or h < 20:
        return image_bgr
    return image_bgr[y : y + h, x : x + w]


def decode_image(data: bytes) -> np.ndarray:
    """Decode uploaded bytes into a 3-channel BGR image."""
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not read that file as an image.")
    return img


def prepare(image_bgr: np.ndarray) -> np.ndarray:
    """Crop and resize to the network's input; returns RGB uint8 (240x240x3)."""
    cropped = crop_brain(image_bgr)
    resized = cv2.resize(cropped, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)


def preprocess(batch_rgb: np.ndarray) -> np.ndarray:
    """RGB uint8 batch -> VGG19 input (BGR, ImageNet mean subtracted)."""
    from tensorflow.keras.applications.vgg19 import preprocess_input

    return preprocess_input(np.asarray(batch_rgb, dtype=np.float32).copy())


def build_model(imagenet: bool = True):
    """VGG19 + classification head. Expects preprocess()-ed input."""
    import tensorflow as tf
    from tensorflow.keras import layers

    inputs = layers.Input((IMG_SIZE, IMG_SIZE, 3), name="image")
    x = inputs
    base = tf.keras.applications.VGG19(
        include_top=False,
        weights="imagenet" if imagenet else None,
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
    )
    for layer in base.layers:
        layer.trainable = layer.name.startswith("block5")
    features = base(x)
    x = layers.GlobalAveragePooling2D(name="gap")(features)
    x = layers.Dropout(0.4, name="drop1")(x)
    x = layers.Dense(128, activation="relu", name="head_dense")(x)
    x = layers.Dropout(0.3, name="drop2")(x)
    outputs = layers.Dense(len(CLASSES), activation="softmax", name="probs")(x)
    return tf.keras.Model(inputs, outputs, name="vgg19_brain_tumor")


def _trained_layers(model):
    """Layers whose weights training changed: VGG19 block5 and the head."""
    base = model.get_layer("vgg19")
    layers = [l for l in base.layers if l.name.startswith("block5") and l.weights]
    layers += [l for l in model.layers if l is not base and l.weights]
    return layers


def save_trained(model, path: Path = WEIGHTS_PATH) -> None:
    arrays = {}
    for layer in _trained_layers(model):
        for i, w in enumerate(layer.get_weights()):
            arrays[f"{layer.name}/{i}"] = w
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def load_trained(model, path: Path = WEIGHTS_PATH) -> None:
    data = np.load(path)
    for layer in _trained_layers(model):
        n = len(layer.get_weights())
        layer.set_weights([data[f"{layer.name}/{i}"] for i in range(n)])


class TumorClassifier:
    """Loads the trained weights once and answers predictions with Grad-CAM."""

    def __init__(self, weights: Path = WEIGHTS_PATH):
        import tensorflow as tf

        self.tf = tf
        self.model = build_model(imagenet=True)
        load_trained(self.model, weights)
        base = self.model.get_layer("vgg19")
        # Split the network at the last conv layer for Grad-CAM:
        # image -> conv features -> pool -> head -> probabilities.
        self._to_conv = tf.keras.Model(base.inputs, base.get_layer(LAST_CONV).output)
        self._pool = base.get_layer("block5_pool")
        self._head = self.model.layers[self.model.layers.index(base) + 1 :]

    def predict(self, image_bgr: np.ndarray) -> dict:
        tf = self.tf
        rgb = prepare(image_bgr)
        conv = self._to_conv(preprocess(rgb[None, ...]), training=False)
        with tf.GradientTape() as tape:
            tape.watch(conv)
            y = self._pool(conv)
            for layer in self._head:
                y = layer(y, training=False)
            probs = y
            idx = int(tf.argmax(probs[0]))
            score = probs[:, idx]
        grads = tape.gradient(score, conv)
        heat = None
        if grads is not None:
            weights = tf.reduce_mean(grads, axis=(0, 1, 2))
            cam = tf.reduce_sum(conv[0] * weights, axis=-1).numpy()
            cam = np.maximum(cam, 0)
            if cam.max() > 0:
                cam = cam / cam.max()
            heat = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))
        p = probs[0].numpy().astype(float)
        return {
            "label": CLASSES[idx],
            "tumor": idx == 1,
            "confidence": float(p[idx]),
            "probabilities": {c: float(v) for c, v in zip(CLASSES, p)},
            "image": rgb,
            "heatmap": heat,
        }


def overlay(rgb: np.ndarray, heat: np.ndarray | None, alpha: float = 0.45) -> np.ndarray:
    """Blend a Grad-CAM heatmap over the (cropped) scan; returns RGB uint8."""
    if heat is None:
        return rgb
    colored = cv2.applyColorMap(np.uint8(255 * heat), cv2.COLORMAP_JET)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    return np.uint8(rgb * (1 - alpha) + colored * alpha)
