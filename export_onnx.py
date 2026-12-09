"""Export the two Keras backbones to ONNX for serving (run after train.py).

    pip install -r requirements-train.txt
    python export_onnx.py

Writes models/effv2s.onnx and models/resnet50v2.onnx, each outputting the
last feature map, and checks they match TensorFlow on a few scans.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
import tensorflow as tf
import tf2onnx

import train
from tumor_model import BACKBONE_NAMES, IMG_SIZE, MODELS_DIR, backbone, preprocess


def main():
    x, _, _ = train.load_dataset(Path(__file__).parent / "archive.zip")
    sample = x[:8]
    for name in BACKBONE_NAMES:
        model, _ = backbone(name)
        path = MODELS_DIR / f"{name}.onnx"
        spec = (tf.TensorSpec((None, IMG_SIZE, IMG_SIZE, 3), tf.float32, name="image"),)
        tf2onnx.convert.from_keras(model, input_signature=spec, opset=17, output_path=str(path))
        batch = preprocess(name, sample)
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        diff = np.abs(sess.run(None, {sess.get_inputs()[0].name: batch})[0] - model.predict(batch, verbose=0)).max()
        print(f"{path.name}: {path.stat().st_size / 1e6:.0f} MB, max difference from TensorFlow {diff:.1e}")


if __name__ == "__main__":
    main()
