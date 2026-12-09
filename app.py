"""NeuroScan: web interface for the VGG19 brain tumor classifier.

    python app.py            # http://127.0.0.1:5000

Uploaded scans are processed in memory and never written to disk.
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path

import cv2
from flask import Flask, jsonify, render_template, request

from tumor_model import WEIGHTS_PATH, TumorClassifier, decode_image, overlay

ROOT = Path(__file__).parent
ALLOWED = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB

if not WEIGHTS_PATH.exists():
    raise SystemExit(f"Model weights not found at {WEIGHTS_PATH}. Run `python train.py` first.")
classifier = TumorClassifier()
METRICS = json.loads((WEIGHTS_PATH.parent / "metrics.json").read_text())


def to_data_url(rgb) -> str:
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return "data:image/png;base64," + base64.b64encode(buf).decode()


def samples() -> list[str]:
    folder = ROOT / "static" / "samples"
    return sorted(p.name for p in folder.iterdir() if p.suffix.lower() in ALLOWED) if folder.exists() else []


@app.get("/")
def index():
    return render_template("index.html", metrics=METRICS, samples=samples())


@app.post("/api/predict")
def predict():
    file = request.files.get("file")
    if file is None or not file.filename:
        return jsonify(error="Choose an MRI image to analyse."), 400
    if Path(file.filename).suffix.lower() not in ALLOWED:
        return jsonify(error="Unsupported file type. Use JPG, PNG, BMP, TIFF or WebP."), 400
    try:
        image = decode_image(file.read())
    except ValueError as exc:
        return jsonify(error=str(exc)), 400

    result = classifier.predict(image)
    return jsonify(
        label=result["label"],
        tumor=result["tumor"],
        confidence=result["confidence"],
        probabilities=result["probabilities"],
        scan=to_data_url(result["image"]),
        heatmap=to_data_url(overlay(result["image"], result["heatmap"])),
    )


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="That file is larger than 10 MB."), 413


if __name__ == "__main__":
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 5000)))
