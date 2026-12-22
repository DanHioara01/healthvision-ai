"""
Food-101 data preparation and tf.data pipeline (Sarcina 3).

Steps:
1. `download_food101()` downloads the official Food-101 archive (5 GB, 101
   classes x 1000 images) into `data/food-101/` and extracts it.
2. `make_splits()` reads the official `meta/train.txt` (75,750 images) and
   `meta/test.txt` (25,250 images) lists:
     - test  -> `data/splits/test.csv` (official test set, never used for training)
     - train -> `data/splits/train.csv` (90%) + `data/splits/val.csv` (10%),
                stratified per class with the fixed seed.
   Each CSV row is `relative_path,label_index`.
3. `build_datasets()` turns the CSV files into a `tf.data.Dataset` pipeline:
   decode -> resize 224x224 -> augment (train only) -> MobileNetV2 preprocess
   -> shuffle/batch/prefetch.
"""

from __future__ import annotations

import csv
import os
import random
import tarfile
import urllib.request
from typing import List, Tuple

from ml.config import (
    BATCH_SIZE,
    DATA_DIR,
    IMG_SHAPE,
    IMG_SIZE,
    NUM_CLASSES,
    RAW_DIR,
    SPLITS_DIR,
    VALIDATION_FRACTION,
)

FOOD101_URL = "https://data.vision.ee.ethz.ch/cvl/food-101.tar.gz"


# ---------------------------------------------------------------- download
def download_food101(dest_dir: str = DATA_DIR, force: bool = False, archive_dir: str | None = None) -> str:
    """
    Download and extract the official Food-101 dataset. Returns the raw folder path.

    If `archive_dir` is given (e.g. a Google Drive folder), the ~5 GB archive is
    cached there and reused in later sessions, so it is downloaded only once.
    The images are always extracted to `dest_dir` (local disk).
    """
    raw_dir = os.path.join(dest_dir, "food-101")
    meta_dir = os.path.join(raw_dir, "meta")
    if os.path.isdir(meta_dir) and not force:
        return raw_dir
    os.makedirs(dest_dir, exist_ok=True)
    if archive_dir:
        os.makedirs(archive_dir, exist_ok=True)
        archive = os.path.join(archive_dir, "food-101.tar.gz")
    else:
        archive = os.path.join(dest_dir, "food-101.tar.gz")
    if not os.path.isfile(archive) or force:
        print(f"Downloading Food-101 from {FOOD101_URL} (~5 GB)...")
        part = archive + ".part"
        urllib.request.urlretrieve(FOOD101_URL, part)
        os.replace(part, archive)  # only a complete download keeps the real name
    else:
        print("Using cached archive:", archive)
    print("Extracting Food-101...")
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(dest_dir)
    if not archive_dir:
        try:
            os.remove(archive)  # free ~5 GB (the extracted images stay)
        except OSError:
            pass
    return raw_dir


# ---------------------------------------------------------------- splits
def _read_meta_list(path: str) -> List[Tuple[str, str]]:
    """Read a Food-101 meta list (`class/image`) and return [(relative_path, class_name)]."""
    rows: List[Tuple[str, str]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            item = line.strip()
            if not item:
                continue
            class_name = item.split("/")[0]
            rows.append((f"images/{item}.jpg", class_name))
    return rows


def make_splits(raw_dir: str = RAW_DIR, splits_dir: str = SPLITS_DIR, seed: int = 42) -> None:
    """Create train.csv / val.csv / test.csv from the official Food-101 meta lists."""
    import json

    class_names = sorted(
        d for d in os.listdir(os.path.join(raw_dir, "images"))
        if os.path.isdir(os.path.join(raw_dir, "images", d))
    )
    if len(class_names) != NUM_CLASSES:
        raise ValueError(f"Expected {NUM_CLASSES} Food-101 classes, found {len(class_names)}")
    label_of = {name: i for i, name in enumerate(class_names)}

    train_items = _read_meta_list(os.path.join(raw_dir, "meta", "train.txt"))
    test_items = _read_meta_list(os.path.join(raw_dir, "meta", "test.txt"))

    rng = random.Random(seed)
    by_class: dict[str, List[str]] = {}
    for rel_path, class_name in train_items:
        by_class.setdefault(class_name, []).append(rel_path)

    train_rows: List[Tuple[str, int]] = []
    val_rows: List[Tuple[str, int]] = []
    for class_name in class_names:
        paths = sorted(by_class[class_name])
        rng.shuffle(paths)
        n_val = int(round(len(paths) * VALIDATION_FRACTION))
        val_rows.extend((p, label_of[class_name]) for p in paths[:n_val])
        train_rows.extend((p, label_of[class_name]) for p in paths[n_val:])
    test_rows = [(p, label_of[c]) for p, c in test_items]

    random.Random(seed).shuffle(train_rows)
    random.Random(seed).shuffle(val_rows)

    os.makedirs(splits_dir, exist_ok=True)
    for name, rows in (("train", train_rows), ("val", val_rows), ("test", test_rows)):
        with open(os.path.join(splits_dir, f"{name}.csv"), "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["relative_path", "label"])
            writer.writerows(rows)

    # Keep the class order used by the model next to the splits and in model/.
    with open(os.path.join(splits_dir, "class_names.json"), "w", encoding="utf-8") as fh:
        json.dump(class_names, fh, indent=2)
    print(
        f"Splits written: train={len(train_rows)}  val={len(val_rows)}  test={len(test_rows)} "
        f"({len(class_names)} classes)"
    )


def dataset_stats(raw_dir: str = RAW_DIR) -> dict:
    """Class distribution exploration (Sarcina 3): images per class in the raw folder."""
    images_dir = os.path.join(raw_dir, "images")
    stats = {}
    for class_name in sorted(os.listdir(images_dir)):
        class_dir = os.path.join(images_dir, class_name)
        if os.path.isdir(class_dir):
            stats[class_name] = sum(1 for f in os.listdir(class_dir) if f.lower().endswith(".jpg"))
    return stats


# ---------------------------------------------------------------- tf.data pipeline
def _read_split_csv(csv_path: str, raw_dir: str, batch_size: int, training: bool, seed: int, cache: bool = False):
    import tensorflow as tf

    paths, labels = [], []
    with open(csv_path, "r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            paths.append(os.path.join(raw_dir, row["relative_path"]))
            labels.append(int(row["label"]))
    if not paths:
        raise ValueError(f"Split {csv_path} is empty")

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))

    def load(path, label):
        image = tf.io.read_file(path)
        image = tf.io.decode_jpeg(image, channels=3)
        image = tf.image.resize(image, [IMG_SIZE, IMG_SIZE])
        return image, label

    ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.map(lambda x, y: (tf.cast(x, tf.float32), y), num_parallel_calls=tf.data.AUTOTUNE)
    if cache:
        ds = ds.cache()
    if training:
        ds = ds.shuffle(1000, seed=seed, reshuffle_each_iteration=True)
        ds = augment_images(ds)
    ds = ds.map(
        lambda x, y: (tf.keras.applications.mobilenet_v2.preprocess_input(x), y),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


def augment_images(ds):
    """Data augmentation applied only to the training split (Sarcina 3)."""
    import tensorflow as tf

    augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal", seed=42),
            tf.keras.layers.RandomRotation(0.12, seed=42),
            tf.keras.layers.RandomZoom(0.12, seed=42),
            tf.keras.layers.RandomContrast(0.10, seed=42),
            tf.keras.layers.RandomTranslation(0.08, 0.08, seed=42),
        ]
    )
    return ds.map(lambda x, y: (augmentation(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)


def build_datasets(
    split: str,
    raw_dir: str = RAW_DIR,
    splits_dir: str = SPLITS_DIR,
    batch_size: int = BATCH_SIZE,
    seed: int = 42,
):
    """
    Build the tf.data pipeline for `train`, `val` or `test`.
    Train gets shuffling + augmentation; val/test are deterministic.
    """
    csv_path = os.path.join(splits_dir, f"{split}.csv")
    return _read_split_csv(csv_path, raw_dir, batch_size, training=(split == "train"), seed=seed, cache=(split != "train"))


def decode_for_display(image_tensor):
    """Reverse MobileNetV2 preprocess_input for a float image in [-1, 1]."""
    return ((image_tensor + 1.0) / 2.0).clip(0, 1)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Prepare Food-101 (download + splits)")
    parser.add_argument("--download", action="store_true", help="Download and extract Food-101 (~5 GB)")
    parser.add_argument("--splits", action="store_true", help="Write train/val/test CSV splits")
    parser.add_argument("--stats", action="store_true", help="Print the images-per-class distribution")
    args = parser.parse_args()
    if args.download:
        download_food101()
    if args.splits:
        make_splits()
    if args.stats:
        stats = dataset_stats()
        values = list(stats.values())
        print(f"classes={len(stats)} images={sum(values)} min/class={min(values)} max/class={max(values)}")
        for name in sorted(stats)[:10]:
            print(f"  {name}: {stats[name]}")


if __name__ == "__main__":
    main()
