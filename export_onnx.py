"""Export the two Keras backbones to 8-bit ONNX models for serving.

    pip install -r requirements-train.txt
    python export_onnx.py      # then: python train.py

Each backbone is converted to ONNX (outputting its last feature map) and
its weights are quantised to 8 bits, which cuts the files and the app's
memory by about 4x so it fits a 512 MB free server. train.py then trains
the classifier heads on features from these exact models.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
import tensorflow as tf
import tf2onnx
from onnxruntime.quantization import QuantType, quantize_dynamic

import train
from tumor_model import BACKBONE_NAMES, IMG_SIZE, MODELS_DIR, backbone, preprocess


def main():
    x, _, _ = train.load_dataset(Path(__file__).parent / "archive.zip")
    sample = x[:16]
    with tempfile.TemporaryDirectory() as tmp:
        for name in BACKBONE_NAMES:
            model, _ = backbone(name)
            fp32 = Path(tmp) / f"{name}.fp32.onnx"
            spec = (tf.TensorSpec((None, IMG_SIZE, IMG_SIZE, 3), tf.float32, name="image"),)
            tf2onnx.convert.from_keras(model, input_signature=spec, opset=17, output_path=str(fp32))
            out = MODELS_DIR / f"{name}.onnx"
            quantize_dynamic(str(fp32), str(out), weight_type=QuantType.QUInt8, op_types_to_quantize=["Conv", "MatMul"])

            batch = preprocess(name, sample)
            sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
            q = sess.run(None, {sess.get_inputs()[0].name: batch})[0].mean(axis=(1, 2))
            ref = model.predict(batch, verbose=0).mean(axis=(1, 2))
            corr = np.corrcoef(q.ravel(), ref.ravel())[0, 1]
            print(f"{out.name}: {out.stat().st_size / 1e6:.0f} MB (8-bit), "
                  f"feature correlation with full-precision TensorFlow {corr:.4f}")


if __name__ == "__main__":
    main()
