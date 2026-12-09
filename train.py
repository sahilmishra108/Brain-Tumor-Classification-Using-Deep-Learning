"""Train the VGG19 brain tumor classifier from archive.zip.

    python train.py

Uses the 253 MRI scans in archive.zip (brain_tumor_dataset/yes|no), split
70/15/15 into train/validation/test with a fixed seed. Writes the weights
to models/, test metrics to models/metrics.json and copies a few held-out
test scans to static/samples/ for the web app.
"""

from __future__ import annotations

import json
import random
import shutil
import zipfile
from pathlib import Path

import cv2
import numpy as np

from tumor_model import CLASSES, IMG_SIZE, WEIGHTS_PATH, build_model, prepare, preprocess, save_trained

ROOT = Path(__file__).parent
SEED = 42


def load_dataset(zip_path: Path):
    images, labels, names = [], [], []
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            parts = info.filename.split("/")
            if len(parts) != 3 or parts[0] != "brain_tumor_dataset" or not parts[2]:
                continue
            label = {"no": 0, "yes": 1}.get(parts[1])
            if label is None:
                continue
            img = cv2.imdecode(np.frombuffer(zf.read(info), np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            images.append(prepare(img))
            labels.append(label)
            names.append(info.filename)
    return np.stack(images), np.array(labels), names


def split(labels, seed=SEED):
    rng = np.random.default_rng(seed)
    train, val, test = [], [], []
    for cls in np.unique(labels):
        idx = rng.permutation(np.flatnonzero(labels == cls))
        n_test = round(len(idx) * 0.15)
        n_val = round(len(idx) * 0.15)
        test += idx[:n_test].tolist()
        val += idx[n_test : n_test + n_val].tolist()
        train += idx[n_test + n_val :].tolist()
    return np.array(train), np.array(val), np.array(test)


def augment(img: np.ndarray, rng: random.Random) -> np.ndarray:
    if rng.random() < 0.5:
        img = img[:, ::-1]
    angle = rng.uniform(-15, 15)
    scale = rng.uniform(0.9, 1.1)
    m = cv2.getRotationMatrix2D((IMG_SIZE / 2, IMG_SIZE / 2), angle, scale)
    m[:, 2] += [rng.uniform(-12, 12), rng.uniform(-12, 12)]
    img = cv2.warpAffine(np.ascontiguousarray(img), m, (IMG_SIZE, IMG_SIZE), borderValue=0)
    img = np.clip(img.astype(np.float32) * rng.uniform(0.85, 1.15), 0, 255)
    return img.astype(np.uint8)


def batches(x, y, batch_size, rng):
    order = list(range(len(x)))
    rng.shuffle(order)
    for i in range(0, len(order), batch_size):
        ids = order[i : i + batch_size]
        yield preprocess(np.stack([augment(x[j], rng) for j in ids])), y[ids]


def fit(model, x_tr, y_tr, x_val, y_val, epochs, lr, patience, tag):
    import tensorflow as tf

    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    rng = random.Random(SEED)
    xv = preprocess(x_val)
    best, best_w, wait = np.inf, model.get_weights(), 0
    for ep in range(1, epochs + 1):
        losses = [model.train_on_batch(xb, yb)[0] for xb, yb in batches(x_tr, y_tr, 16, rng)]
        val_loss, val_acc = model.evaluate(xv, y_val, verbose=0)
        print(f"[{tag}] epoch {ep:2d}  train_loss {np.mean(losses):.4f}  "
              f"val_loss {val_loss:.4f}  val_acc {val_acc:.3f}", flush=True)
        if val_loss < best - 1e-4:
            best, best_w, wait = val_loss, model.get_weights(), 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.set_weights(best_w)


def main():
    import tensorflow as tf

    tf.keras.utils.set_random_seed(SEED)
    x, y, names = load_dataset(ROOT / "archive.zip")
    tr, va, te = split(y)
    print(f"{len(x)} scans: {int((y == 1).sum())} tumor, {int((y == 0).sum())} no tumor; "
          f"train {len(tr)}, val {len(va)}, test {len(te)}", flush=True)

    model = build_model()
    base = model.get_layer("vgg19")

    # Stage 1: train the new head with the whole backbone frozen.
    base.trainable = False
    fit(model, x[tr], y[tr], x[va], y[va], epochs=12, lr=1e-3, patience=4, tag="head")

    # Stage 2: fine-tune VGG19's last conv block with a small learning rate.
    base.trainable = True
    for layer in base.layers:
        layer.trainable = layer.name.startswith("block5")
    fit(model, x[tr], y[tr], x[va], y[va], epochs=15, lr=1e-5, patience=5, tag="fine-tune")

    probs = model.predict(preprocess(x[te]), verbose=0)
    pred = probs.argmax(1)
    yt = y[te]
    tp = int(((pred == 1) & (yt == 1)).sum())
    tn = int(((pred == 0) & (yt == 0)).sum())
    fp = int(((pred == 1) & (yt == 0)).sum())
    fn = int(((pred == 0) & (yt == 1)).sum())
    metrics = {
        "test_images": int(len(te)),
        "accuracy": round((tp + tn) / len(te), 4),
        "tumor_recall": round(tp / max(tp + fn, 1), 4),
        "tumor_precision": round(tp / max(tp + fp, 1), 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "split": {"train": int(len(tr)), "val": int(len(va)), "test": int(len(te)), "seed": SEED},
    }
    print(json.dumps(metrics, indent=2))

    save_trained(model)
    (WEIGHTS_PATH.parent / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    # Held-out scans for the app's "try a sample" buttons.
    samples = ROOT / "static" / "samples"
    shutil.rmtree(samples, ignore_errors=True)
    samples.mkdir(parents=True)
    with zipfile.ZipFile(ROOT / "archive.zip") as zf:
        for cls in (0, 1):
            picks = [i for i in te if y[i] == cls][:3]
            for k, i in enumerate(picks, 1):
                ext = Path(names[i]).suffix.lower()
                prefix = "tumor" if cls else "no_tumor"
                (samples / f"{prefix}_{k}{ext}").write_bytes(zf.read(names[i]))
    print(f"Saved {WEIGHTS_PATH.relative_to(ROOT)} and samples for classes {CLASSES}")


if __name__ == "__main__":
    main()
