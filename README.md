# Brain Tumor Classification Using Deep Learning

Detects brain tumors in MRI scans with a fine-tuned **VGG19** network, served through **NeuroScan**, a Flask web app that shows the verdict, the model's confidence and a **Grad-CAM heatmap** of the region that drove the decision.

![NeuroScan interface](docs/screenshot.jpg)

## Results

Measured on **38 held-out test scans** the model never saw during training:

| Metric | Score |
| --- | --- |
| Accuracy | **86.8%** |
| Tumor recall (tumors caught) | 95.7% (22 of 23) |
| Tumor precision | 84.6% |

Confusion matrix (rows = truth): no tumor 11 correct / 4 flagged as tumor · tumor 22 caught / 1 missed.
Full numbers are in [`models/metrics.json`](models/metrics.json).

## How it works

1. **Crop to the brain.** Each scan is blurred and thresholded, and the largest contour is used to cut away the black border around the skull.
2. **Resize** to 240 × 240 and apply VGG19's ImageNet preprocessing.
3. **Classify** with VGG19 (pretrained on ImageNet): a new head (global average pooling → dense 128 → softmax) is trained first with the backbone frozen, then the last convolutional block (`block5`) is fine-tuned with a small learning rate. Training uses random flips, rotations, zoom, shifts and brightness changes.
4. **Explain** with Grad-CAM on `block5_conv4`, overlaid on the scan.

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

The fine-tuned layers are in `models/` (34 MB). On first start Keras downloads the standard VGG19 ImageNet weights (80 MB) once and caches them. To retrain from scratch (about 25 minutes on a laptop CPU):

```bash
python train.py
```

## Dataset

`archive.zip` holds the public [Brain MRI Images for Brain Tumor Detection](https://www.kaggle.com/datasets/navoneel/brain-mri-images-for-brain-tumor-detection) dataset: **253 scans**, 155 with a tumor and 98 without. `train.py` reads it directly from the zip and splits it 70 / 15 / 15 (train / validation / test) per class with a fixed seed.

## Project structure

| Path | What it is |
| --- | --- |
| `app.py` | Flask server: upload endpoint and web page |
| `tumor_model.py` | Model definition, preprocessing (brain crop) and Grad-CAM |
| `train.py` | Training and evaluation script |
| `models/` | Trained weights and test metrics |
| `templates/`, `static/` | Web interface; `static/samples/` holds held-out test scans |
| `Advance DL Project Brain Tumor Image Classification.ipynb` | Original exploration notebook |
| `archive.zip` | Dataset |

## Limitations

This is a student research project, **not a medical device**. It was trained on 253 images from a single public dataset and only answers *tumor / no tumor*: it does not identify the tumor type, size or location, and has not been validated clinically. Never use it to diagnose or rule out disease.

## Tech stack

Python · TensorFlow / Keras · VGG19 · OpenCV · NumPy · Flask · HTML, CSS, JavaScript

## Author

**Sahil Mishra** · [GitHub @sahilmishra108](https://github.com/sahilmishra108) · sahilvatsa959@gmail.com

## License

[MIT](LICENSE)
