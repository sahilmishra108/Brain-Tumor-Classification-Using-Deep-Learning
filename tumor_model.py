"""Model, preprocessing and heatmaps shared by train.py and app.py.

The classifier is an ensemble of two ImageNet-pretrained CNNs,
EfficientNetV2-S and ResNet50V2. Each one turns the scan into a feature
vector (global average pooling of its last feature map), a logistic
regression head trained on our MRI scans turns that into a tumor
probability, and the two probabilities are averaged.

Only the small heads are stored in models/heads.npz; the backbones'
standard ImageNet weights are downloaded by Keras once and cached.

Because each head is linear on top of global average pooling, its class
activation map (CAM) is exact: the head's weights applied to every
position of the last feature map. That is the heatmap the app shows.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

IMG_SIZE = 240
CLASSES = ("No tumor", "Tumor")
HEADS_PATH = Path(__file__).parent / "models" / "heads.npz"
BACKBONE_NAMES = ("effv2s", "resnet50v2")


def backbone(name: str):
    """(Keras model returning the last feature map, preprocess function)."""
    from tensorflow.keras import applications as A

    ctor, prep = {
        "effv2s": (A.EfficientNetV2S, A.efficientnet_v2.preprocess_input),
        "resnet50v2": (A.ResNet50V2, A.resnet_v2.preprocess_input),
    }[name]
    model = ctor(include_top=False, weights="imagenet", input_shape=(IMG_SIZE, IMG_SIZE, 3))
    return model, prep


def crop_brain(image_bgr: np.ndarray) -> np.ndarray:
    """Crop the scan to the brain's bounding box (drops the black border).

    Same idea as the notebook: blur, threshold, take the largest contour
    and cut out its bounding box. Falls back to the full image.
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
    """Crop and resize to the network input; returns RGB uint8 (240x240x3)."""
    cropped = crop_brain(image_bgr)
    resized = cv2.resize(cropped, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


class TumorClassifier:
    """Loads both backbones and the trained heads once; predicts with a CAM."""

    def __init__(self, heads: Path = HEADS_PATH):
        data = np.load(heads)
        self.members = []
        for name in BACKBONE_NAMES:
            model, prep = backbone(name)
            # Fold the scaler into the weights: logit = f @ w + b.
            scale = data[f"{name}/scale"]
            w = data[f"{name}/coef"] / scale
            b = float(data[f"{name}/intercept"] - (data[f"{name}/mean"] * w).sum())
            self.members.append((model, prep, w.astype(np.float32), b))

    def predict(self, image_bgr: np.ndarray) -> dict:
        rgb = prepare(image_bgr)
        probs, cams = [], []
        for model, prep, w, b in self.members:
            fmap = model(prep(rgb[None].astype(np.float32)), training=False).numpy()[0]
            probs.append(_sigmoid(fmap.mean(axis=(0, 1)) @ w + b))
            cams.append(fmap @ w)  # per-position contribution to the tumor logit
        p_tumor = float(np.mean(probs))
        tumor = p_tumor >= 0.5

        heat = np.zeros((IMG_SIZE, IMG_SIZE), np.float32)
        for cam in cams:
            cam = cam if tumor else -cam  # show evidence for the predicted class
            cam = np.maximum(cam - np.median(cam), 0)
            if cam.max() > 0:
                cam = cam / cam.max()
            heat += cv2.resize(cam.astype(np.float32), (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_CUBIC)
        heat = np.clip(heat / len(cams), 0, 1)

        return {
            "label": CLASSES[int(tumor)],
            "tumor": tumor,
            "confidence": p_tumor if tumor else 1 - p_tumor,
            "probabilities": {"No tumor": 1 - p_tumor, "Tumor": p_tumor},
            "image": rgb,
            "heatmap": heat,
        }


def overlay(rgb: np.ndarray, heat: np.ndarray | None, alpha: float = 0.45) -> np.ndarray:
    """Blend a heatmap over the (cropped) scan; returns RGB uint8."""
    if heat is None:
        return rgb
    colored = cv2.applyColorMap(np.uint8(255 * heat), cv2.COLORMAP_JET)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    return np.uint8(rgb * (1 - alpha) + colored * alpha)
