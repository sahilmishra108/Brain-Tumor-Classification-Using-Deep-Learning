"""Train and evaluate the brain tumor classifier from archive.zip.

    python train.py              # train the ensemble, score it on the test set
    python train.py --compare    # also re-run the backbone comparison (slow)

Uses the 253 MRI scans in archive.zip (brain_tumor_dataset/yes|no), split
70/15/15 per class with a fixed seed. Train + validation (215 scans) are
used for everything: picking the backbones and regularisation by 5-fold
cross-validation, and fitting the final heads. The 38 test scans are
scored once, at the end.

Writes models/heads.npz, models/metrics.json and copies held-out test
scans to static/samples/ for the web app.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tumor_model import BACKBONE_NAMES, HEADS_PATH, IMG_SIZE, MODELS_DIR, prepare, preprocess

ROOT = Path(__file__).parent
SEED = 42
N_AUG = 6  # augmented copies of every training scan
C = 0.001  # logistic regression regularisation, chosen by cross-validation
CANDIDATES = ("vgg19", "resnet50v2", "densenet121", "effv2b0", "effv2s", "convnext_tiny")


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


def get_backbone(name):
    from tensorflow.keras import applications as A

    if name in BACKBONE_NAMES:
        from tumor_model import backbone

        return backbone(name)
    ctor, prep = {
        "vgg19": (A.VGG19, A.vgg19.preprocess_input),
        "densenet121": (A.DenseNet121, A.densenet.preprocess_input),
        "effv2b0": (A.EfficientNetV2B0, A.efficientnet_v2.preprocess_input),
        "convnext_tiny": (A.ConvNeXtTiny, A.convnext.preprocess_input),
    }[name]
    return ctor(include_top=False, weights="imagenet", input_shape=(IMG_SIZE, IMG_SIZE, 3)), prep


def _onnx_pooled(name):
    """Pooled features from the exact ONNX model the app serves."""
    import onnxruntime as ort

    sess = ort.InferenceSession(str(MODELS_DIR / f"{name}.onnx"), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0].name

    def run(batch_rgb):
        # One scan at a time, like the app: 8-bit (dynamically quantised) models
        # scale activations per call, so batching would change the features.
        out = [sess.run(None, {inp: preprocess(name, img[None])})[0].mean(axis=(1, 2)) for img in batch_rgb]
        return np.concatenate(out)

    return run


def _keras_pooled(name):
    import tensorflow as tf

    fmap_model, prep = get_backbone(name)
    model = tf.keras.Sequential([fmap_model, tf.keras.layers.GlobalAveragePooling2D()])
    return lambda batch_rgb: model.predict(prep(batch_rgb.astype(np.float32).copy()), batch_size=16, verbose=0)


def features(name, x, cache: Path | None):
    """Pooled features for every scan, plus N_AUG augmented copies.

    The served backbones use their ONNX models (run export_onnx.py first),
    so the heads are trained on exactly the features the app computes.
    """
    path = cache / f"{name}.npz" if cache else None
    if path and path.exists():
        d = np.load(path)
        return d["orig"], d["aug"]
    pooled = _onnx_pooled(name) if name in BACKBONE_NAMES else _keras_pooled(name)
    rng = random.Random(0)
    t = time.time()
    orig = pooled(x)
    aug = np.stack([pooled(np.stack([augment(i, rng) for i in x])) for _ in range(N_AUG)])
    print(f"  {name}: {orig.shape[1]}-d features in {time.time() - t:.0f}s", flush=True)
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, orig=orig, aug=aug)
    return orig, aug


def fit_head(orig, aug, idx, y, c=C):
    X = np.concatenate([orig[idx]] + [aug[k][idx] for k in range(len(aug))])
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=5000))
    return clf.fit(X, np.tile(y[idx], len(aug) + 1))


def cv_accuracy(feats, dev, y, c=C, seeds=(0, 1, 2)):
    """Mean 5-fold CV accuracy on original (non-augmented) dev scans."""
    accs = []
    for seed in seeds:
        p = np.zeros(len(dev))
        for f_tr, f_te in StratifiedKFold(5, shuffle=True, random_state=seed).split(dev, y[dev]):
            p[f_te] = np.mean([fit_head(o, a, dev[f_tr], y, c).predict_proba(o[dev[f_te]])[:, 1] for o, a in feats], 0)
        accs.append(((p > 0.5) == y[dev]).mean())
    return float(np.mean(accs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", action="store_true", help="cross-validate all candidate backbones")
    ap.add_argument("--cache", type=Path, default=None, help="folder to cache extracted features")
    args = ap.parse_args()

    x, y, names = load_dataset(ROOT / "archive.zip")
    tr, va, te = split(y)
    dev = np.concatenate([tr, va])
    print(f"{len(x)} scans: {int(y.sum())} tumor, {int((y == 0).sum())} no tumor; "
          f"train+val {len(dev)}, test {len(te)}", flush=True)

    if args.compare:
        for name in CANDIDATES:
            o, a = features(name, x, args.cache)
            for c in (0.001, 0.01, 0.1):
                print(f"{name:14s} C={c:<6} cv_acc={cv_accuracy([(o, a)], dev, y, c):.3f}", flush=True)

    feats = [features(n, x, args.cache) for n in BACKBONE_NAMES]
    cv = cv_accuracy(feats, dev, y)
    print(f"ensemble {'+'.join(BACKBONE_NAMES)}: 5-fold CV accuracy {cv:.3f}", flush=True)

    heads, p_test = {}, []
    for name, (o, a) in zip(BACKBONE_NAMES, feats):
        clf = fit_head(o, a, dev, y)
        sc, lr = clf.named_steps["standardscaler"], clf.named_steps["logisticregression"]
        heads |= {f"{name}/mean": sc.mean_, f"{name}/scale": sc.scale_,
                  f"{name}/coef": lr.coef_[0], f"{name}/intercept": lr.intercept_[0]}
        p_test.append(clf.predict_proba(o[te])[:, 1])
    # Steadier estimate than 38 test scans: 5-fold CV over all 253, 5 repeats.
    cv_all = cv_accuracy(feats, np.arange(len(y)), y, seeds=range(5))
    print(f"5-fold x 5 CV accuracy over all {len(y)} scans: {cv_all:.3f}", flush=True)

    pred = (np.mean(p_test, 0) >= 0.5).astype(int)
    yt = y[te]
    tp = int(((pred == 1) & (yt == 1)).sum())
    tn = int(((pred == 0) & (yt == 0)).sum())
    fp = int(((pred == 1) & (yt == 0)).sum())
    fn = int(((pred == 0) & (yt == 1)).sum())
    metrics = {
        "model": "EfficientNetV2-S + ResNet50V2 ensemble (ImageNet features, logistic regression heads)",
        "test_images": int(len(te)),
        "accuracy": round((tp + tn) / len(te), 4),
        "tumor_recall": round(tp / max(tp + fn, 1), 4),
        "tumor_precision": round(tp / max(tp + fp, 1), 4),
        "specificity": round(tn / max(tn + fp, 1), 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "cv_accuracy_train_val": round(cv, 4),
        "cv_accuracy_all_scans": round(cv_all, 4),
        "split": {"train": int(len(tr)), "val": int(len(va)), "test": int(len(te)), "seed": SEED},
    }
    print(json.dumps(metrics, indent=2))

    HEADS_PATH.parent.mkdir(exist_ok=True)
    np.savez(HEADS_PATH, **heads)
    (HEADS_PATH.parent / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    samples = ROOT / "static" / "samples"
    shutil.rmtree(samples, ignore_errors=True)
    samples.mkdir(parents=True)
    with zipfile.ZipFile(ROOT / "archive.zip") as zf:
        for cls in (0, 1):
            for k, i in enumerate([i for i in te if y[i] == cls][:3], 1):
                prefix = "tumor" if cls else "no_tumor"
                (samples / f"{prefix}_{k}{Path(names[i]).suffix.lower()}").write_bytes(zf.read(names[i]))
    print(f"Saved {HEADS_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
