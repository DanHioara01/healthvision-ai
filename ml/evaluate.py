"""
Model evaluation on the Food-101 test split (Sarcina 6).

Metrics:
- top-1 accuracy, top-5 accuracy
- precision, recall, F1 (macro and weighted, scikit-learn)
- confusion matrix (101 x 101, saved as CSV and PNG)
- per-class accuracy, best / worst classes, most frequent confusions

Usage:
    python -m ml.evaluate --model experiments/runs/E3_mobilenetv2_finetune/model.keras
    python -m ml.evaluate --model model/food101_mobilenetv2.keras --out experiments/final_eval
"""

from __future__ import annotations

import argparse
import csv
import json
import os

from ml import config as C

TOP_CONFUSIONS = 20


def _load_class_names(splits_dir: str = C.SPLITS_DIR) -> list[str]:
    path = os.path.join(splits_dir, "class_names.json")
    if os.path.isfile(path):
        return json.load(open(path, encoding="utf-8"))
    return json.load(open(C.CLASS_NAMES_PATH, encoding="utf-8"))


def _load_test_ds(split: str = "test", batch_size: int = C.BATCH_SIZE, raw_dir: str = C.RAW_DIR, splits_dir: str = C.SPLITS_DIR, num_classes: int = C.NUM_CLASSES):
    """Deterministic tf.data.Dataset (no shuffle, no augmentation) with integer labels."""
    import tensorflow as tf

    paths, labels = [], []
    with open(os.path.join(splits_dir, f"{split}.csv"), "r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            paths.append(os.path.join(raw_dir, row["relative_path"]))
            labels.append(int(row["label"]))

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))

    def load(path, label):
        img = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
        img = tf.image.resize(img, [C.IMG_SIZE, C.IMG_SIZE])
        img = tf.keras.applications.mobilenet_v2.preprocess_input(tf.cast(img, tf.float32))
        return img, label

    return ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size).prefetch(tf.data.AUTOTUNE)


def predict_dataset(model, ds):
    """Return (y_true, probabilities) for a batched dataset."""
    import numpy as np

    probs, ys = [], []
    for x, y in ds:
        probs.append(model.predict(x, verbose=0))
        ys.append(np.asarray(y))
    return np.concatenate(ys), np.concatenate(probs)


def compute_metrics(y_true, probs, class_names: list[str]) -> dict:
    """Compute every metric required by Sarcina 6 from true labels and probabilities."""
    import numpy as np
    from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support

    y_pred = probs.argmax(axis=1)
    n = len(y_true)
    top1 = float(np.mean(y_pred == y_true))
    k = min(5, probs.shape[1])
    top_k = np.argsort(probs, axis=1)[:, -k:]
    top5 = float(np.mean([int(y) in row for y, row in zip(y_true, top_k)]))

    present = sorted(set(int(y) for y in y_true) | set(int(p) for p in y_pred))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=present, average=None, zero_division=0
    )
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    p_w, r_w, f1_w, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    per_class = []
    for idx in labels:
        total = int(cm[idx].sum())
        per_class.append(
            {
                "index": idx,
                "class": class_names[idx],
                "support": total,
                "accuracy": round(float(cm[idx, idx]) / total * 100, 2) if total else 0.0,
                "precision": round(float(precision[present.index(idx)]) * 100, 2) if idx in present else 0.0,
                "recall": round(float(recall[present.index(idx)]) * 100, 2) if idx in present else 0.0,
                "f1": round(float(f1[present.index(idx)]) * 100, 2) if idx in present else 0.0,
            }
        )
    ranked = sorted([c for c in per_class if c["support"] > 0], key=lambda c: c["accuracy"])
    confusions = []
    for i in labels:
        for j in labels:
            if i != j and cm[i, j] > 0:
                confusions.append(
                    {"true": class_names[i], "predicted": class_names[j], "count": int(cm[i, j])}
                )
    confusions.sort(key=lambda c: -c["count"])

    return {
        "samples": int(n),
        "num_classes": len(class_names),
        "top1_accuracy": round(top1 * 100, 2),
        "top5_accuracy": round(top5 * 100, 2),
        "precision_macro": round(float(p_macro) * 100, 2),
        "recall_macro": round(float(r_macro) * 100, 2),
        "f1_macro": round(float(f1_macro) * 100, 2),
        "precision_weighted": round(float(p_w) * 100, 2),
        "recall_weighted": round(float(r_w) * 100, 2),
        "f1_weighted": round(float(f1_w) * 100, 2),
        "best_classes": ranked[-10:][::-1],
        "worst_classes": ranked[:10],
        "per_class": per_class,
        "confusions": confusions[:TOP_CONFUSIONS],
        "confusion_matrix": cm.tolist(),
        "sklearn_report": classification_report(
            y_true, y_pred, labels=labels, target_names=class_names, output_dict=True, zero_division=0
        ),
    }


def save_evaluation(metrics: dict, out_dir: str) -> None:
    """Write metrics.json, per-class CSV, confusions CSV, confusion matrix PNG and the report."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    os.makedirs(out_dir, exist_ok=True)
    light = {k: v for k, v in metrics.items() if k not in ("confusion_matrix", "sklearn_report", "per_class")}
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump({**metrics}, fh, indent=2)

    with open(os.path.join(out_dir, "per_class_metrics.csv"), "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["index", "class", "support", "accuracy", "precision", "recall", "f1"])
        writer.writeheader()
        writer.writerows(metrics["per_class"])

    with open(os.path.join(out_dir, "top_confusions.csv"), "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["true", "predicted", "count"])
        writer.writeheader()
        writer.writerows(metrics["confusions"])

    cm = np.asarray(metrics["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(14, 14))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(f"Food-101 confusion matrix (top-1 {metrics['top1_accuracy']}%, top-5 {metrics['top5_accuracy']}%)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "confusion_matrix.png"), dpi=140)
    plt.close(fig)

    with open(os.path.join(out_dir, "classification_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(f"Top-1 accuracy: {metrics['top1_accuracy']}%\n")
        fh.write(f"Top-5 accuracy: {metrics['top5_accuracy']}%\n")
        fh.write(f"Macro    P/R/F1: {metrics['precision_macro']} / {metrics['recall_macro']} / {metrics['f1_macro']}\n")
        fh.write(f"Weighted P/R/F1: {metrics['precision_weighted']} / {metrics['recall_weighted']} / {metrics['f1_weighted']}\n\n")
        fh.write("Best classes:\n")
        for c in metrics["best_classes"]:
            fh.write(f"  {c['class']}: accuracy {c['accuracy']}%  F1 {c['f1']}%\n")
        fh.write("\nWorst classes:\n")
        for c in metrics["worst_classes"]:
            fh.write(f"  {c['class']}: accuracy {c['accuracy']}%  F1 {c['f1']}%\n")
        fh.write("\nMost frequent confusions:\n")
        for c in metrics["confusions"]:
            fh.write(f"  {c['true']} -> {c['predicted']}: {c['count']}\n")
    print(json.dumps(light, indent=2))


def evaluate_model(
    model,
    split: str = "test",
    out_dir: str | None = None,
    class_names: list[str] | None = None,
    raw_dir: str = C.RAW_DIR,
    splits_dir: str = C.SPLITS_DIR,
) -> dict:
    """Run predictions on `split`, compute and save all metrics. Returns the metrics dict."""
    class_names = class_names or _load_class_names(splits_dir)
    ds = _load_test_ds(split=split, raw_dir=raw_dir, splits_dir=splits_dir, num_classes=len(class_names))
    y_true, probs = predict_dataset(model, ds)
    metrics = compute_metrics(y_true, probs, class_names)
    if out_dir:
        save_evaluation(metrics, out_dir)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained Food-101 model")
    parser.add_argument("--model", required=True, help="Path to a .keras model")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--out", default=None, help="Output folder (default: next to the model)")
    args = parser.parse_args()

    import tensorflow as tf

    from ml.seed import set_seed

    set_seed(C.SEED)
    model = tf.keras.models.load_model(args.model)
    out_dir = args.out or os.path.join(os.path.dirname(os.path.abspath(args.model)), f"evaluation_{args.split}")
    evaluate_model(model, split=args.split, out_dir=out_dir)


if __name__ == "__main__":
    main()
