"""
Systematic error analysis with Grad-CAM (Sarcina 7).

Runs a trained model over a split (test by default), collects the
misclassified images and writes, for at least 20 of them:
  - true class, predicted class, confidence, top-3
  - a Grad-CAM overlay (what the model looked at)
  - an automatic cause suggestion (and an empty `notes` column for manual review)

Outputs (in `--out`):
  errors.csv              one row per analysed error
  error_analysis.md       readable table (real class, predicted class, confidence, cause)
  gradcam/<index>_<true>_as_<pred>.png
  gallery_<n>.png         contact sheets of 4x2 errors with titles

Usage:
    python -m ml.error_analysis --model experiments/runs/E3_mobilenetv2_finetune/model.keras --split test
"""

from __future__ import annotations

import argparse
import csv
import json
import os

from ml import config as C
from ml.evaluate import _load_class_names, predict_dataset
from ml.gradcam import explain_image

SIMILAR_FAMILIES = [
    {"steak", "filet_mignon", "prime_rib", "pork_chop", "baby_back_ribs"},
    {"greek_salad", "caesar_salad", "caprese_salad", "beet_salad", "seaweed_salad"},
    {"chocolate_cake", "red_velvet_cake", "carrot_cake", "cheesecake", "strawberry_shortcake", "bread_pudding"},
    {"donuts", "beignets", "churros", "cup_cakes", "macarons", "waffles", "pancakes", "french_toast"},
    {"dumplings", "gyoza", "ravioli", "gnocchi", "pelmeni", "samosa"},
    {"pizza", "bruschetta", "garlic_bread", "grilled_cheese_sandwich"},
    {"ramen", "pho", "miso_soup", "hot_and_sour_soup", "lobster_bisque", "clam_chowder"},
    {"sushi", "sashimi", "tuna_tartare", "beef_tartare", "beef_carpaccio"},
    {"chicken_wings", "chicken_curry", "chicken_quesadilla", "fried_calamari", "crab_cakes", "fish_and_chips"},
    {"hamburger", "cheeseburger", "hot_dog", "club_sandwich", "pulled_pork_sandwich", "lobster_roll_sandwich", "croque_madame"},
    {"ice_cream", "frozen_yogurt", "panna_cotta", "creme_brulee", "tiramisu", "chocolate_mousse"},
    {"pad_thai", "fried_rice", "bibimbap", "paella", "risotto", "macaroni_and_cheese", "lasagna"},
    {"spring_rolls", "takoyaki", "nachos", "onion_rings", "french_fries", "poutine", "deviled_eggs"},
]


def suggest_cause(true_class: str, pred_class: str, confidence: float, top3: list[dict]) -> str:
    """First-pass hypothesis for the mistake; a human fills the final `notes` column."""
    for family in SIMILAR_FAMILIES:
        if true_class in family and pred_class in family:
            return "Clase din aceeasi familie culinara (aspect vizual foarte similar)"
    t_words = set(true_class.split("_")) - {"and", "with"}
    p_words = set(pred_class.split("_"))
    if t_words & p_words:
        return "Nume/ingredient comun; modelul confunda varianta de preparare"
    if confidence >= 80:  # confidence is a percentage (0-100)
        return "Eroare cu incredere mare: obiectul arata ca clasa prezisa (ambiguitate vizuala)"
    if confidence >= 50:
        return "Aspect/culoare similare, context neclar in imagine"
    return "Incredere mica: obiect partial vizibil, fundal incarcat sau mai multe alimente"


def analyze_errors(model, split: str = "test", out_dir: str | None = None, min_errors: int = 20, max_errors: int = 24, raw_dir: str = C.RAW_DIR, splits_dir: str = C.SPLITS_DIR) -> list[dict]:
    """Find misclassified images, explain the top `max_errors` with Grad-CAM, save the report."""
    import numpy as np

    class_names = _load_class_names(splits_dir)
    out_dir = out_dir or os.path.join(C.EXPERIMENTS_DIR, "error_analysis")
    gradcam_dir = os.path.join(out_dir, "gradcam")
    os.makedirs(gradcam_dir, exist_ok=True)

    paths, labels = [], []
    with open(os.path.join(splits_dir, f"{split}.csv"), "r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            paths.append(os.path.join(raw_dir, row["relative_path"]))
            labels.append(int(row["label"]))

    from ml.evaluate import _load_test_ds

    y_true, probs = predict_dataset(model, _load_test_ds(split=split, raw_dir=raw_dir, splits_dir=splits_dir, num_classes=len(class_names)))
    y_pred = probs.argmax(axis=1)
    errors_idx = np.where(y_pred != y_true)[0]
    total_errors = len(errors_idx)
    print(f"Misclassified: {total_errors} / {len(y_true)} ({total_errors / max(1, len(y_true)) * 100:.2f}%)")

    # Most confident mistakes first: those are the most useful to inspect.
    errors_idx = sorted(errors_idx.tolist(), key=lambda i: -float(probs[i].max()))
    limit = max(min_errors, max_errors)
    selected = errors_idx[:limit]

    rows = []
    for n, idx in enumerate(selected, start=1):
        top = np.argsort(probs[idx])[::-1][:3]
        top3 = [{"class": class_names[int(i)], "confidence": round(float(probs[idx][int(i)]) * 100, 2)} for i in top]
        true_class = class_names[int(y_true[idx])]
        pred_class = class_names[int(y_pred[idx])]
        conf = top3[0]["confidence"]
        out_png = os.path.join(gradcam_dir, f"{n:02d}_{true_class}_as_{pred_class}.png")
        try:
            explain_image(paths[idx], model, class_names, out_path=out_png)
        except Exception as exc:  # Grad-CAM needs a layer named LAST_CONV_LAYER
            print(f"Grad-CAM skipped for {paths[idx]}: {exc}")
            out_png = ""
        rows.append(
            {
                "no": n,
                "index": int(idx),
                "image": os.path.relpath(paths[idx], raw_dir),
                "true_class": true_class,
                "predicted_class": pred_class,
                "confidence": conf,
                "top3": "; ".join(f"{t['class']} {t['confidence']}%" for t in top3),
                "cause": suggest_cause(true_class, pred_class, conf, top3),
                "notes": "",
                "gradcam": os.path.relpath(out_png, out_dir) if out_png else "",
            }
        )

    # CSV + Markdown
    with open(os.path.join(out_dir, "errors.csv"), "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["no"])
        writer.writeheader()
        writer.writerows(rows)

    md = [
        f"# Analiza erorilor - split `{split}`",
        "",
        f"- Total imagini: {len(y_true)}",
        f"- Clasificate gresit: {total_errors} ({total_errors / max(1, len(y_true)) * 100:.2f}%)",
        f"- Erori analizate cu Grad-CAM: {len(rows)} (cele cu cea mai mare incredere)",
        "",
        "| # | Imagine | Clasa reala | Clasa prezisa | Incredere | Top-3 | Cauza sugerata | Observatii |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        md.append(
            f"| {r['no']} | `{r['image']}` | {r['true_class']} | {r['predicted_class']} | {r['confidence']}% | {r['top3']} | {r['cause']} |  |"
        )
    md += ["", "## Galerie Grad-CAM", ""]
    for r in rows:
        if r["gradcam"]:
            md.append(f"### {r['no']}. {r['true_class']} -> {r['predicted_class']} ({r['confidence']}%)")
            md.append(f"![{r['no']}]({r['gradcam']})")
            md.append("")
    with open(os.path.join(out_dir, "error_analysis.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md))

    _make_gallery(rows, out_dir)
    summary = {
        "split": split,
        "total_images": int(len(y_true)),
        "errors": int(total_errors),
        "error_rate": round(total_errors / max(1, len(y_true)) * 100, 2),
        "analysed": len(rows),
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"Error analysis saved in {out_dir}")
    return rows


def _make_gallery(rows: list[dict], out_dir: str, per_sheet: int = 8) -> None:
    """Contact sheets with 4x2 Grad-CAM overlays and titles (true -> predicted)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    usable = [r for r in rows if r["gradcam"] and os.path.isfile(os.path.join(out_dir, r["gradcam"]))]
    for sheet in range(0, len(usable), per_sheet):
        chunk = usable[sheet : sheet + per_sheet]
        fig, axes = plt.subplots(2, 4, figsize=(18, 8))
        for ax in axes.flat:
            ax.axis("off")
        for ax, r in zip(axes.flat, chunk):
            ax.imshow(plt.imread(os.path.join(out_dir, r["gradcam"])))
            ax.set_title(f"{r['true_class']} -> {r['predicted_class']} ({r['confidence']}%)", fontsize=8)
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"gallery_{sheet // per_sheet + 1}.png"), dpi=120)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Error analysis + Grad-CAM for misclassified Food-101 images")
    parser.add_argument("--model", required=True)
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--out", default=None)
    parser.add_argument("--min-errors", type=int, default=20)
    parser.add_argument("--max-errors", type=int, default=24)
    parser.add_argument("--raw-dir", default=C.RAW_DIR, help="Food-101 folder (default: data/food-101)")
    parser.add_argument("--splits-dir", default=C.SPLITS_DIR, help="CSV splits folder (default: data/splits)")
    args = parser.parse_args()

    import tensorflow as tf

    model = tf.keras.models.load_model(args.model)
    analyze_errors(
        model,
        split=args.split,
        out_dir=args.out,
        min_errors=args.min_errors,
        max_errors=args.max_errors,
        raw_dir=args.raw_dir,
        splits_dir=args.splits_dir,
    )


if __name__ == "__main__":
    main()
