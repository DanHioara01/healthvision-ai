"""
Sarcina 10: test the deployed app pipeline on 30 real food photos.

For every photo in `data/own_photos/` (see `labels.csv`) the script calls the
same classifier the Flask app uses (`backend.classifier`), compares the top-1
prediction with the real label and checks the nutrition calculation.

Outputs:
  experiments/own_photos/results.csv
  experiments/own_photos/summary.md

Usage:
    .venv\\Scripts\\python.exe -m ml.own_photos_test
"""

from __future__ import annotations

import csv
import json
import os

from ml import config as C

OUT_DIR = os.path.join(C.EXPERIMENTS_DIR, "own_photos")


def main() -> None:
    import sys

    ROOT = C.ROOT_DIR
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)

    from backend.classifier import get_classifier
    from database.seed import load_food101_nutrition

    os.makedirs(OUT_DIR, exist_ok=True)
    nutrition = load_food101_nutrition()
    classifier = get_classifier()
    rows = list(csv.DictReader(open(os.path.join(C.OWN_PHOTOS_DIR, "labels.csv"), encoding="utf-8")))

    results = []
    for r in rows:
        path = os.path.join(C.OWN_PHOTOS_DIR, r["file"])
        with open(path, "rb") as fh:
            image_bytes = fh.read()
        pred = classifier.classify(image_bytes, filename_hint=r["file"])
        top5 = [t["class"] for t in classifier.top3(image_bytes, filename_hint=r["file"], k=5)]
        true_label = r["label"]
        conf = pred["confidence"]
        meta = nutrition.get(pred["predicted_class"], {})
        grams = meta.get("portion", 100)
        kcal = round(meta.get("kcal", 0) * grams / 100.0, 1)
        results.append(
            {
                "file": r["file"],
                "true_class": true_label,
                "predicted_class": pred["predicted_class"],
                "confidence": conf,
                "accepted": pred["accepted"],
                "top1_correct": pred["predicted_class"] == true_label,
                "top5_correct": true_label in top5,
                "estimated_grams": grams,
                "estimated_kcal": kcal,
                "engine": pred["engine"],
            }
        )
        print(f"{r['file']:24s} -> {pred['predicted_class']:22s} {conf:5.1f}%  {'OK' if results[-1]['top1_correct'] else 'MISS'}")

    n = len(results)
    top1 = sum(x["top1_correct"] for x in results)
    top5 = sum(x["top5_correct"] for x in results)
    accepted = [x for x in results if x["accepted"]]
    accepted_ok = sum(x["top1_correct"] for x in accepted)

    with open(os.path.join(OUT_DIR, "results.csv"), "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    lines = [
        "# Test pe 30 de fotografii reale (Sarcina 10)",
        "",
        f"- Motor: `{results[0]['engine']}`",
        f"- Imagini testate: {n}",
        f"- Top-1 corect: {top1}/{n} ({top1 / n * 100:.1f}%)",
        f"- Top-5 corect: {top5}/{n} ({top5 / n * 100:.1f}%)",
        f"- Acceptate peste pragul de incredere: {len(accepted)}/{n}; corecte dintre ele: {accepted_ok}/{max(1, len(accepted))}",
        "",
        "| Imagine | Clasa reala | Clasa prezisa | Incredere | Acceptat | Top-1 | Top-5 | Portie (g) | kcal estimate |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for x in results:
        lines.append(
            f"| {x['file']} | {x['true_class']} | {x['predicted_class']} | {x['confidence']}% | "
            f"{'da' if x['accepted'] else 'nu'} | {'da' if x['top1_correct'] else 'nu'} | "
            f"{'da' if x['top5_correct'] else 'nu'} | {x['estimated_grams']} | {x['estimated_kcal']} |"
        )
    lines += ["", "## Erori si limite observate", ""]
    misses = [x for x in results if not x["top1_correct"]]
    if not misses:
        lines.append("Nicio eroare top-1 pe acest set.")
    for x in misses:
        lines.append(
            f"- `{x['file']}`: real `{x['true_class']}`, prezis `{x['predicted_class']}` ({x['confidence']}%"
            + (", sub prag)" if not x["accepted"] else ")")
        )
    with open(os.path.join(OUT_DIR, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print(json.dumps({"n": n, "top1": top1, "top5": top5, "accepted": len(accepted), "accepted_correct": accepted_ok}, indent=2))


if __name__ == "__main__":
    main()
