# Brain Tumor Classification Using Deep Learning

Detects brain tumors in MRI scans with an ensemble of two pretrained CNNs (**EfficientNetV2-S** and **ResNet50V2**), served through **NeuroScan**, a Flask web app that shows the verdict, the model's confidence and a **heatmap** of the region that drove the decision.

![NeuroScan interface](docs/screenshot.jpg)

## Results

| Evaluation | Accuracy |
| --- | --- |
| 5-fold cross-validation over all 253 scans (5 repeats) | **91.9%** |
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

For reference, the original notebook's VGG19 reached about 70% validation accuracy. Over all 253 scans, VGG19 features cross-validate at 88.1% against the ensemble's 91.9%.

## How it works

1. **Crop to the brain.** Each scan is blurred and thresholded, and the largest contour's bounding box cuts away the black border around the skull.
2. **Resize** to 240 × 240.
3. **Extract features** with EfficientNetV2-S and ResNet50V2 (ImageNet weights, global average pooling).
4. **Classify** each feature vector with a logistic regression head trained on the MRI scans (plus 6 augmented copies of each: flips, rotations, zoom, shifts, brightness), then average the two tumor probabilities.
5. **Explain.** Because each head is linear on pooled features, its class activation map is exact: the head's weights applied to every position of the last feature map. The two maps are averaged and overlaid on the scan.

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

The trained heads are tiny (`models/heads.npz`). On first start Keras downloads the standard EfficientNetV2-S and ResNet50V2 ImageNet weights (about 175 MB) once and caches them.

To retrain (about 10 minutes on a laptop CPU; add `--compare` to re-run the backbone comparison, about 30 minutes more):

```bash
python train.py --cache features
```

## Dataset

`archive.zip` holds the public [Brain MRI Images for Brain Tumor Detection](https://www.kaggle.com/datasets/navoneel/brain-mri-images-for-brain-tumor-detection) dataset: **253 scans**, 155 with a tumor and 98 without. `train.py` reads it directly from the zip and splits it 70 / 15 / 15 (train / validation / test) per class with a fixed seed.

## Project structure

| Path | What it is |
| --- | --- |
| `app.py` | Flask server: upload endpoint and web page |
| `tumor_model.py` | Backbones, preprocessing (brain crop), ensemble prediction and heatmaps |
| `train.py` | Feature extraction, cross-validation, training and test evaluation |
| `models/` | Trained classifier heads and metrics |
| `templates/`, `static/` | Web interface; `static/samples/` holds held-out test scans |
| `Advance DL Project Brain Tumor Image Classification.ipynb` | Original exploration notebook |
| `archive.zip` | Dataset |

## Limitations

This is a student research project, **not a medical device**. It was trained on 253 images from a single public dataset and only answers *tumor / no tumor*: it does not identify the tumor type, size or location, and has not been validated clinically. Never use it to diagnose or rule out disease.

## Tech stack

Python · TensorFlow / Keras · EfficientNetV2 · ResNet50V2 · scikit-learn · OpenCV · NumPy · Flask · HTML, CSS, JavaScript

## Author

**Sahil Mishra** · [GitHub @sahilmishra108](https://github.com/sahilmishra108) · sahilvatsa959@gmail.com

## License

[MIT](LICENSE)
