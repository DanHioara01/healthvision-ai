"""
Smoke test for the ML code (no Food-101 download needed).

Creates a tiny synthetic 101-class dataset of random images in a temporary
folder, builds the tf.data pipeline, trains every model for 1 step, runs the
evaluation metrics and Grad-CAM. This checks that the code paths work; it
says nothing about real accuracy.

Usage:
    python -m ml.smoke_test
"""

from __future__ import annotations

import csv
import json
import os
import tempfile

from ml import config as C


def make_synthetic_dataset(per_class: int = 2, seed: int = 0) -> str:
    """Write random JPEG images for all 101 classes and train/val CSVs. Returns the dataset folder."""
    import numpy as np
    from PIL import Image

    root = os.path.join(tempfile.gettempdir(), "hv_smoke_food101")
    images_dir = os.path.join(root, "images")
    splits_dir = os.path.join(root, "splits")
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(splits_dir, exist_ok=True)

    rng = np.random.default_rng(seed)
    class_names = json.load(open(C.CLASS_NAMES_PATH, encoding="utf-8"))
    rows = []
    for label, class_name in enumerate(class_names):
        class_dir = os.path.join(images_dir, class_name)
        os.makedirs(class_dir, exist_ok=True)
        for i in range(per_class):
            rel = f"images/{class_name}/synthetic_{i}.jpg"
            path = os.path.join(root, rel)
            if not os.path.isfile(path):
                # Smooth random color blobs so decode + resize + normalize are exercised
                base = rng.integers(0, 255, size=(3,), dtype=np.uint8)
                arr = np.clip(base + rng.normal(0, 25, size=(240, 320, 3)), 0, 255).astype(np.uint8)
                Image.fromarray(arr).save(path, quality=85)
            rows.append((rel, label))

    with open(os.path.join(splits_dir, "class_names.json"), "w", encoding="utf-8") as fh:
        json.dump(class_names, fh, indent=2)
    for split in ("train", "val", "test"):
        with open(os.path.join(splits_dir, f"{split}.csv"), "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["relative_path", "label"])
            writer.writerows(rows)
    return root


def run_smoke() -> None:
    from ml.evaluate import evaluate_model
    from ml.gradcam import explain_image
    from ml.models import build_baseline_cnn, build_transfer_model, prepare_fine_tuning
    from ml.data import build_datasets

    tf = __import__("tensorflow")
    root = make_synthetic_dataset(per_class=2)
    splits_dir = os.path.join(root, "splits")
    class_names = json.load(open(C.CLASS_NAMES_PATH, encoding="utf-8"))

    train_ds = build_datasets("train", raw_dir=root, splits_dir=splits_dir, batch_size=64)
    val_ds = build_datasets("val", raw_dir=root, splits_dir=splits_dir, batch_size=64)
    xb, yb = next(iter(train_ds))
    print("pipeline batch:", xb.shape, xb.dtype, float(tf.reduce_min(xb)), float(tf.reduce_max(xb)), yb.shape)

    one_hot = lambda ds: ds.map(lambda x, y: (x, tf.one_hot(y, C.NUM_CLASSES)))
    for name, builder in (("baseline", build_baseline_cnn), ("transfer", build_transfer_model)):
        model = builder()
        model.fit(one_hot(train_ds), validation_data=one_hot(val_ds), epochs=1, verbose=0)
        print(f"{name}: 1 step OK, output {model.output_shape}")

    model = build_transfer_model()
    prepare_fine_tuning(model, C.FINE_TUNE_AT, C.LR_FINETUNE)
    trainable = int(sum(int(tf.size(w)) for w in model.trainable_weights))
    print("finetune trainable params:", trainable)
    assert trainable > 0

    val_ds_int = build_datasets("val", raw_dir=root, splits_dir=splits_dir, batch_size=64)
    metrics = evaluate_model(
        model,
        split="val",
        out_dir=os.path.join(C.EXPERIMENTS_DIR, "smoke_eval"),
        class_names=class_names,
        raw_dir=root,
        splits_dir=splits_dir,
    )
    print("metrics top1/top5:", metrics["top1_accuracy"], metrics["top5_accuracy"])

    sample = os.path.join(root, "images", class_names[0], "synthetic_0.jpg")
    info = explain_image(sample, model, class_names, out_path=os.path.join(C.EXPERIMENTS_DIR, "smoke_eval", "gradcam_example.png"))
    print("gradcam OK:", info["predicted_class"], info["confidence"])


if __name__ == "__main__":
    run_smoke()
