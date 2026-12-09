# Brain Tumor Classification Using Deep Learning

Detects brain tumors in MRI scans with an ensemble of two pretrained CNNs (**EfficientNetV2-S** and **ResNet50V2**), served through **NeuroScan**, a clinical-style web viewer that shows the model's impression, its confidence and a **heatmap** of the region that drove the decision.

**Live demo: [neuroscan-aqxo.onrender.com](https://neuroscan-aqxo.onrender.com)** (free hosting: the first visit after a quiet spell takes about a minute to wake up)

![NeuroScan interface](docs/screenshot.jpg)

## The interface

- **Case intake:** case ID, age, sex, scan date, sequence and a note. These stay in the browser; only the image is sent, and it is never stored.
- **Image viewer:** scan, heatmap overlay or side by side; zoom (wheel or buttons), pan (drag), brightness, contrast, invert and heatmap opacity; case details in the image corners.
- **Findings panel:** model impression, tumor probability on a gauge with the decision threshold, a confidence band (high ≥ 90%, moderate 70–90%, low < 70%), the attention region and a suggested action.
- **Printable report:** one-page A4 report with case details, the analysed slice, the heatmap and the findings.
- **Session worklist:** every case analysed in the tab, clickable to reopen.
- **Example cases:** six held-out scans to try without uploading anything.

On the 38 held-out scans, all five errors came with moderate or low confidence (75% or less), so the confidence band is a useful warning sign.

## Results

| Evaluation | Accuracy |
| --- | --- |
| 5-fold cross-validation over all 253 scans (5 repeats) | **92.0%** |
| 38 held-out test scans, scored once | 86.8% (33 of 38) |

On the test scans it caught 21 of 23 tumors (91.3% recall) with 87.5% precision; confusion matrix (rows = truth): no tumor 12 correct / 3 flagged as tumor · tumor 21 caught / 2 missed.

With only 38 test scans, a single scan moves accuracy by 2.6 points, so the cross-validated figure is the steadier estimate. Full numbers are in [`models/metrics.json`](models/metrics.json).

### Choosing the model

Six ImageNet backbones were compared by 5-fold cross-validation on the 215 training + validation scans only (test scans untouched), each with a logistic regression head on pooled features:

| Backbone | CV accuracy |
| --- | --- |
| **EfficientNetV2-S + ResNet50V2 (ensemble)** | **93.2%** |
| EfficientNetV2-S | 91.6% |
| ResNet50V2 | 90.5% |
| EfficientNetV2-B0 | 88.5% |
| DenseNet121 | 88.4% |
| VGG19 | 87.8% |
| ConvNeXt-Tiny | 87.0% |

For reference, the original notebook's VGG19 reached about 70% validation accuracy. Over all 253 scans, VGG19 features cross-validate at 88.1% against the ensemble's 92.0%.

## How it works

1. **Crop to the brain.** Each scan is blurred and thresholded, and the largest contour's bounding box cuts away the black border around the skull.
2. **Resize** to 240 × 240.
3. **Extract features** with EfficientNetV2-S and ResNet50V2 (ImageNet weights, global average pooling).
4. **Classify** each feature vector with a logistic regression head trained on the MRI scans (plus 6 augmented copies of each: flips, rotations, zoom, shifts, brightness), then average the two tumor probabilities.
5. **Explain.** Because each head is linear on pooled features, its class activation map is exact: the head's weights applied to every position of the last feature map. The two maps are averaged and overlaid on the scan.

At serving time both networks run as **8-bit ONNX** models (20 MB and 23 MB) with ONNX Runtime instead of TensorFlow: a scan takes about 0.3 s on a CPU and the app needs about 160 MB of memory, so it fits free hosting. The classifier heads are trained on features from these exact 8-bit models (one scan at a time, as the app runs them), so every number above is what the deployed app does.

## Run it

Requires Python 3.10–3.13.

```bash
git clone https://github.com/sahilmishra108/Brain-Tumor-Classification-Using-Deep-Learning.git
cd Brain-Tumor-Classification-Using-Deep-Learning
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000, drop in an MRI image or click one of the sample scans. Uploaded scans are processed in memory and never saved.

The app needs no TensorFlow: `requirements.txt` is just ONNX Runtime, OpenCV, NumPy, Flask and Gunicorn.

To retrain, install the training extras and run the two scripts (about 10 minutes on a laptop CPU; add `--compare` to re-run the backbone comparison, about 30 minutes more):

```bash
pip install -r requirements-train.txt
python train.py --cache features
python export_onnx.py
```

## Deploy for free (Render)

The repo includes a [`render.yaml`](render.yaml) blueprint for Render's free plan (512 MB):

1. Sign in at [render.com](https://render.com) with GitHub.
2. **New → Blueprint**, pick this repository, and click **Apply**.
3. The first build takes a few minutes; the app is then live at `https://neuroscan-xxxx.onrender.com`.

Free services sleep after 15 minutes without visits; the first request after that takes about a minute while it wakes up.

## Dataset

`archive.zip` holds the public [Brain MRI Images for Brain Tumor Detection](https://www.kaggle.com/datasets/navoneel/brain-mri-images-for-brain-tumor-detection) dataset: **253 scans**, 155 with a tumor and 98 without. `train.py` reads it directly from the zip and splits it 70 / 15 / 15 (train / validation / test) per class with a fixed seed.

## Project structure

| Path | What it is |
| --- | --- |
| `app.py` | Flask server: upload endpoint, health check and web page |
| `tumor_model.py` | Preprocessing (brain crop), ONNX ensemble prediction and heatmaps |
| `train.py` | Feature extraction, cross-validation, training and test evaluation |
| `export_onnx.py` | Exports both backbones from Keras to ONNX |
| `models/` | ONNX backbones, trained classifier heads and metrics |
| `render.yaml` | Free Render deployment |
| `requirements.txt`, `requirements-train.txt` | Serving and training dependencies |
| `templates/`, `static/` | Web interface; `static/samples/` holds held-out test scans |
| `Advance DL Project Brain Tumor Image Classification.ipynb` | Original exploration notebook |
| `archive.zip` | Dataset |

## Limitations

This is a student research project, **not a medical device**. It was trained on 253 images from a single public dataset and only answers *tumor / no tumor*: it does not identify the tumor type, size or location, and has not been validated clinically. Never use it to diagnose or rule out disease.

## Tech stack

Python · TensorFlow / Keras · EfficientNetV2 · ResNet50V2 · ONNX Runtime · scikit-learn · OpenCV · NumPy · Flask · Gunicorn · HTML, CSS, JavaScript

## Author

**Sahil Mishra** · [GitHub @sahilmishra108](https://github.com/sahilmishra108) · sahilvatsa959@gmail.com

## License

[MIT](LICENSE)
