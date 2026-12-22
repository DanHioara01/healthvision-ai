"""
Training entry point for the HealthVision AI experiments (Sarcina 4-5).

Experiments:
  E1_baseline_cnn           small CNN trained from scratch (baseline)
  E2_mobilenetv2_transfer   MobileNetV2 (frozen ImageNet base) + new 101-class head
  E3_mobilenetv2_finetune   E2 fine-tuned on the top MobileNetV2 layers

Usage (Colab GPU or any machine with TensorFlow):
    python -m ml.data                 # optional: download Food-101 + make splits
    python -m ml.train --experiment E1_baseline_cnn
    python -m ml.train --experiment E2_mobilenetv2_transfer
    python -m ml.train --experiment E3_mobilenetv2_finetune
    python -m ml.train --experiment all
    python -m ml.train --experiment E2_mobilenetv2_transfer --smoke   # synthetic data, 1 epoch
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import time

from ml import config as C
from ml.experiment_log import append_log
from ml.models import (
    build_baseline_cnn,
    build_transfer_model,
    count_trainable_params,
    prepare_fine_tuning,
)
from ml.seed import set_seed

EXPERIMENTS = {
    "E1_baseline_cnn": {
        "kind": "baseline",
        "model": "CNN simplu (4 blocuri Conv-BN-MaxPool)",
        "strategy": "Antrenat de la zero",
        "epochs": C.EPOCHS_BASELINE,
        "lr": C.LR_BASELINE,
        "augmentation": "Da",
        "notes": "Baseline pentru comparatie",
    },
    "E2_mobilenetv2_transfer": {
        "kind": "transfer",
        "model": "MobileNetV2 (ImageNet) + cap nou 101 clase",
        "strategy": "Transfer Learning (baza inghetata)",
        "epochs": C.EPOCHS_HEAD,
        "lr": C.LR_HEAD,
        "augmentation": "Da",
        "notes": "Doar capul de clasificare este antrenat",
    },
    "E3_mobilenetv2_finetune": {
        "kind": "finetune",
        "model": "MobileNetV2 + cap 101 clase",
        "strategy": f"Fine-tuning de la stratul {C.FINE_TUNE_AT}",
        "epochs": C.EPOCHS_FINETUNE,
        "lr": C.LR_FINETUNE,
        "augmentation": "Da",
        "notes": "EarlyStopping + ReduceLROnPlateau; porneste din E2",
    },
}


def _keras():
    import tensorflow as tf

    return tf


def _one_hot(ds):
    tf = _keras()
    return ds.map(lambda x, y: (x, tf.one_hot(y, C.NUM_CLASSES)))


def _callbacks(exp_dir: str):
    tf = _keras()
    os.makedirs(exp_dir, exist_ok=True)
    log_path = os.path.join(exp_dir, "training_log.csv")
    try:
        # Keras 3: append=True keeps the rows of the epochs before a resume.
        csv_logger = tf.keras.callbacks.CSVLogger(log_path, append=True)
    except TypeError:  # older Keras always appends
        csv_logger = tf.keras.callbacks.CSVLogger(log_path)
    return [
        tf.keras.callbacks.ModelCheckpoint(
            os.path.join(exp_dir, "model.keras"),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        # Saved every epoch so a disconnected session can resume where it stopped.
        tf.keras.callbacks.ModelCheckpoint(
            os.path.join(exp_dir, "last_model.keras"),
            save_best_only=False,
            save_freq="epoch",
            verbose=0,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=C.EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=C.REDUCE_LR_FACTOR,
            patience=C.REDUCE_LR_PATIENCE,
            min_lr=C.MIN_LR,
            verbose=1,
        ),
        csv_logger,
    ]


def _top5_accuracy(probs, labels) -> float:
    """Top-5 accuracy from a probability matrix and integer labels."""
    import numpy as np

    top5 = np.argsort(probs, axis=1)[:, -5:]
    return float(np.mean([int(y) in row for y, row in zip(labels, top5)]))


def _eval_dataset(model, ds) -> dict:
    import numpy as np

    probs_list, y_list = [], []
    for x, y in ds:
        probs_list.append(model.predict(x, verbose=0))
        y_list.append(np.asarray(y))
    probs = np.concatenate(probs_list)
    y = np.concatenate(y_list)
    if probs.ndim == 2 and probs.shape[1] == C.NUM_CLASSES:
        top1 = float(np.mean(probs.argmax(axis=1) == y))
        return {"top1": round(top1 * 100, 2), "top5": round(_top5_accuracy(probs, y) * 100, 2)}
    return {"top1": 0.0, "top5": 0.0}


def _csv_history(exp_dir: str) -> dict:
    """Read training_log.csv (written by CSVLogger, appended on resume)."""
    hist: dict = {}
    path = os.path.join(exp_dir, "training_log.csv")
    if not os.path.isfile(path):
        return hist
    with open(path, "r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            for key, value in row.items():
                try:
                    hist.setdefault(key, []).append(float(value))
                except (TypeError, ValueError):
                    pass
    return hist


def train_experiment(name: str, epochs: int | None = None, smoke: bool = False, resume: bool = True) -> dict:
    """Train one experiment and log it. Returns the logged entry.

    With `resume=True` (default) a finished experiment (result.json) is skipped and
    an unfinished one continues from `last_model.keras` at the next epoch, so the
    notebook can be re-run after a Colab disconnect.
    """
    set_seed(C.SEED)
    tf = _keras()
    spec = EXPERIMENTS[name]
    exp_dir = os.path.join(C.EXPERIMENTS_DIR, "smoke" if smoke else "runs", name)
    os.makedirs(exp_dir, exist_ok=True)

    result_path = os.path.join(exp_dir, "result.json")
    if resume and not smoke and os.path.isfile(result_path):
        with open(result_path, "r", encoding="utf-8") as fh:
            entry = json.load(fh)
        print(f"[{name}] already finished (val_top1={entry.get('val_top1')}) - skipped. Delete {exp_dir} to train again.")
        return entry

    if smoke:
        from ml.smoke_test import make_synthetic_dataset

        raw_dir = make_synthetic_dataset(per_class=2)
        splits_dir = os.path.join(raw_dir, "splits")
        batch_size = 64
        epochs = 1
    else:
        raw_dir, splits_dir = C.RAW_DIR, C.SPLITS_DIR
        batch_size = C.BATCH_SIZE
        epochs = epochs or spec["epochs"]

    from ml.data import build_datasets as _build

    train_ds = _build("train", raw_dir=raw_dir, splits_dir=splits_dir, batch_size=batch_size, seed=C.SEED)
    val_ds = _build("val", raw_dir=raw_dir, splits_dir=splits_dir, batch_size=batch_size, seed=C.SEED)

    last_ckpt = os.path.join(exp_dir, "last_model.keras")
    initial_epoch = len(_csv_history(exp_dir).get("loss", [])) if resume else 0
    resumed = initial_epoch > 0 and os.path.isfile(last_ckpt)
    if not resumed and initial_epoch > 0:
        # No checkpoint to continue from: start clean so the CSV matches the epochs.
        try:
            os.remove(os.path.join(exp_dir, "training_log.csv"))
        except OSError:
            pass
        initial_epoch = 0
    if resumed:
        print(f"[{name}] resuming from epoch {initial_epoch + 1}/{epochs} ({last_ckpt})")

    if spec["kind"] == "baseline":
        model = tf.keras.models.load_model(last_ckpt) if resumed else build_baseline_cnn()
    elif spec["kind"] == "transfer":
        model = tf.keras.models.load_model(last_ckpt) if resumed else build_transfer_model()
    else:  # finetune: continue from the E2 transfer model (or from its own last epoch)
        if resumed:
            model = tf.keras.models.load_model(last_ckpt)
        else:
            prev = os.path.join(C.EXPERIMENTS_DIR, "smoke" if smoke else "runs", "E2_mobilenetv2_transfer", "model.keras")
            if not os.path.isfile(prev):
                print("E2 model not found - training the transfer model first.")
                train_experiment("E2_mobilenetv2_transfer", epochs=epochs, smoke=smoke)
            model = tf.keras.models.load_model(prev)
        prepare_fine_tuning(model, C.FINE_TUNE_AT, C.LR_FINETUNE)

    params = count_trainable_params(model)
    print(f"[{name}] trainable={params['trainable']:,} frozen={params['frozen']:,} -> {exp_dir}")
    model.summary()

    train_fit = _one_hot(train_ds)
    val_fit = _one_hot(val_ds)

    # Keep the best model of the earlier epochs safe: ModelCheckpoint (save_best_only)
    # would overwrite it with the first epoch of a resumed run.
    best_path = os.path.join(exp_dir, "model.keras")
    backup_best = os.path.join(exp_dir, "best_before_resume.keras")
    prev_val = _csv_history(exp_dir).get("val_accuracy", []) if resumed else []
    prev_best = max(prev_val) if prev_val else None
    if resumed and os.path.isfile(best_path):
        shutil.copyfile(best_path, backup_best)

    started = time.time()
    if initial_epoch < epochs:
        history = model.fit(
            train_fit,
            validation_data=val_fit,
            epochs=epochs,
            initial_epoch=initial_epoch,
            callbacks=_callbacks(exp_dir),
        )
        hist = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    else:
        hist = {}
    duration = round(time.time() - started, 1)

    csv_hist = _csv_history(exp_dir)
    csv_hist.pop("epoch", None)
    if csv_hist.get("loss"):
        hist = csv_hist

    if prev_best is not None and os.path.isfile(backup_best):
        new_val = csv_hist.get("val_accuracy", [])[len(prev_val):]
        if not new_val or prev_best >= max(new_val):
            shutil.copyfile(backup_best, best_path)  # the earlier best stays the best
        os.remove(backup_best)

    # Always keep a model file, even when ModelCheckpoint never improved (smoke runs).
    if not os.path.isfile(best_path):
        model.save(best_path)

    best = tf.keras.models.load_model(best_path)
    val_metrics = _eval_dataset(best, val_ds)

    with open(os.path.join(exp_dir, "history.json"), "w", encoding="utf-8") as fh:
        json.dump(hist, fh, indent=2)

    entry = {
        "id": name,
        "model": spec["model"],
        "strategy": spec["strategy"],
        "epochs": len(hist.get("loss", [])),
        "lr": spec["lr"],
        "augmentation": spec["augmentation"],
        "val_top1": val_metrics["top1"],
        "val_top5": val_metrics["top5"],
        "val_loss": round(float(min(hist.get("val_loss", [0]))), 4),
        "train_time": duration,
        "trainable_params": params["trainable"],
        "notes": spec["notes"] + (" [SMOKE - date sintetice]" if smoke else ""),
    }
    if not smoke:
        append_log(entry)
    with open(os.path.join(exp_dir, "result.json"), "w", encoding="utf-8") as fh:
        json.dump(entry, fh, indent=2)
    print(f"[{name}] DONE val_top1={entry['val_top1']} val_top5={entry['val_top5']} in {duration}s")
    return entry


def main() -> None:
    parser = argparse.ArgumentParser(description="HealthVision AI training (Food-101, MobileNetV2)")
    parser.add_argument("--experiment", required=True, choices=list(EXPERIMENTS.keys()) + ["all"])
    parser.add_argument("--epochs", type=int, default=None, help="Override the epoch count")
    parser.add_argument("--smoke", action="store_true", help="Tiny synthetic dataset, 1 epoch (checks the code only)")
    args = parser.parse_args()

    if args.smoke:
        train_experiment(args.experiment if args.experiment != "all" else "E2_mobilenetv2_transfer", args.epochs, smoke=True)
        return

    from ml.data import download_food101, make_splits

    os.makedirs(C.DATA_DIR, exist_ok=True)
    download_food101()
    if not os.path.isfile(os.path.join(C.SPLITS_DIR, "test.csv")):
        make_splits()

    names = list(EXPERIMENTS.keys()) if args.experiment == "all" else [args.experiment]
    for name in names:
        train_experiment(name, epochs=args.epochs)


if __name__ == "__main__":
    main()
