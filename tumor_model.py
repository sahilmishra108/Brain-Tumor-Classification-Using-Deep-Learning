"""Model, preprocessing and heatmaps shared by train.py and app.py.

The classifier is an ensemble of two ImageNet-pretrained CNNs,
EfficientNetV2-S and ResNet50V2. Each one turns the scan into a feature
vector (global average pooling of its last feature map), a logistic
regression head trained on our MRI scans turns that into a tumor
probability, and the two probabilities are averaged.

At serving time the backbones run as ONNX models (models/*.onnx, exported
from Keras by export_onnx.py) with ONNX Runtime, so the app needs no
TensorFlow and fits in about 400 MB of memory. The heads live in
models/heads.npz.

Because each head is linear on top of global average pooling, its class
activation map (CAM) is exact: the head's weights applied to every
position of the last feature map. That is the heatmap the app shows.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import cv2
import numpy as np

IMG_SIZE = 240
CLASSES = ("No tumor", "Tumor")
MODELS_DIR = Path(__file__).parent / "models"
HEADS_PATH = MODELS_DIR / "heads.npz"
BACKBONE_NAMES = ("effv2s", "resnet50v2")
DISPLAY_NAMES = {"effv2s": "EfficientNetV2-S", "resnet50v2": "ResNet50V2"}


def preprocess(name: str, batch_rgb: np.ndarray) -> np.ndarray:
    """RGB 0-255 batch -> backbone input (matches keras' preprocess_input)."""
    x = np.asarray(batch_rgb, dtype=np.float32)
    if name == "resnet50v2":
        return x / 127.5 - 1.0
    return x.copy()  # EfficientNetV2 rescales inside the network


def backbone(name: str):
    """Keras backbone returning the last feature map (training/export only)."""
    from tensorflow.keras import applications as A

    ctor = {"effv2s": A.EfficientNetV2S, "resnet50v2": A.ResNet50V2}[name]
    model = ctor(include_top=False, weights="imagenet", input_shape=(IMG_SIZE, IMG_SIZE, 3))
    return model, lambda x: preprocess(name, x)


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


def describe_region(heat: np.ndarray, rgb: np.ndarray) -> str:
    """Plain-language location and extent of the strongest attention."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    brain = gray > 20
    hot = (heat >= 0.5) & brain
    if not hot.any():
        return "Diffuse, no focal region"
    ys, xs = np.nonzero(hot)
    cy, cx = ys.mean() / heat.shape[0], xs.mean() / heat.shape[1]
    vert = "upper" if cy < 0.4 else "lower" if cy > 0.6 else "central"
    horiz = "left" if cx < 0.4 else "right" if cx > 0.6 else "midline"
    where = "central" if vert == "central" and horiz == "midline" else f"{vert} {horiz}".replace("central ", "")
    share = hot.sum() / max(brain.sum(), 1)
    extent = "focal" if share < 0.15 else "moderate" if share < 0.35 else "broad"
    return f"{extent.capitalize()}, image {where} ({share:.0%} of brain area)"


class TumorClassifier:
    """Loads both ONNX backbones and the trained heads once."""

    def __init__(self, models_dir: Path = MODELS_DIR):
        import onnxruntime as ort

        data = np.load(models_dir / "heads.npz")
        opts = ort.SessionOptions()
        opts.enable_cpu_mem_arena = False  # keeps idle memory low on small hosts
        opts.intra_op_num_threads = int(os.environ.get("ORT_THREADS", "0") or 0)
        self.members = []
        for name in BACKBONE_NAMES:
            sess = ort.InferenceSession(str(models_dir / f"{name}.onnx"), opts, providers=["CPUExecutionProvider"])
            # Fold the scaler into the weights: logit = f @ w + b.
            scale = data[f"{name}/scale"]
            w = (data[f"{name}/coef"] / scale).astype(np.float32)
            b = float(data[f"{name}/intercept"] - (data[f"{name}/mean"] * w).sum())
            self.members.append((name, sess, sess.get_inputs()[0].name, w, b))

    def predict(self, image_bgr: np.ndarray) -> dict:
        t0 = time.perf_counter()
        rgb = prepare(image_bgr)
        member_probs, cams = {}, []
        for name, sess, input_name, w, b in self.members:
            fmap = sess.run(None, {input_name: preprocess(name, rgb[None])})[0][0]
            member_probs[DISPLAY_NAMES[name]] = float(_sigmoid(fmap.mean(axis=(0, 1)) @ w + b))
            cams.append(fmap @ w)  # per-position contribution to the tumor logit
        p_tumor = float(np.mean(list(member_probs.values())))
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
            "members": member_probs,
            "region": describe_region(heat, rgb),
            "image": rgb,
            "heatmap": heat,
            "original_size": [int(image_bgr.shape[1]), int(image_bgr.shape[0])],
            "ms": round((time.perf_counter() - t0) * 1000),
        }


def heat_rgba(heat: np.ndarray) -> np.ndarray:
    """Heatmap as RGBA (jet colours, alpha rising with attention) for overlay in the browser."""
    colored = cv2.applyColorMap(np.uint8(255 * heat), cv2.COLORMAP_JET)
    rgba = cv2.cvtColor(colored, cv2.COLOR_BGR2RGBA)
    rgba[..., 3] = np.uint8(255 * np.clip(heat * 1.6, 0, 1))
    return rgba
