"""
Download real, labelled food photos for the Sarcina 10 test (30 own photos).

The photos come from the public Food-101 validation split (ethernz/food101 on
Hugging Face, served by the datasets-server API). They are not used for
training our model and cover 15 classes x 2 photos.

Usage:
    .venv\\Scripts\\python.exe data\\fetch_test_photos.py
"""

from __future__ import annotations

import csv
import json
import os
import urllib.parse
import urllib.request

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT_DIR, "data", "own_photos")
SAMPLES_DIR = os.path.join(ROOT_DIR, "frontend", "static", "samples")
CLASS_NAMES_PATH = os.path.join(ROOT_DIR, "model", "class_names.json")

API = "https://datasets-server.huggingface.co"
DATASET = "ethz/food101"
SPLIT = "validation"

# 15 classes x 2 photos = 30 test photos
TEST_CLASSES = [
    "pizza", "pancakes", "greek_salad", "sushi", "hamburger",
    "apple_pie", "caesar_salad", "donuts", "ice_cream", "french_fries",
    "chicken_wings", "cheesecake", "steak", "tacos", "waffles",
]

# Demo photos shown in the Scanner "Quick test" chips
DEMO_SAMPLES = {
    "pizza": "pizza_sample.jpg",
    "pancakes": "pancakes_sample.jpg",
    "greek_salad": "greek_salad_sample.jpg",
}


def _get_json(url: str, attempts: int = 4):
    import time

    last = None
    for attempt in range(attempts):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "HealthVisionAI/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.load(resp)
        except Exception as exc:  # transient network error -> retry
            last = exc
            time.sleep(1.5 * (attempt + 1))
    raise last


def _download(url: str, path: str, attempts: int = 4) -> None:
    import time

    last = None
    for attempt in range(attempts):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "HealthVisionAI/1.0"})
            with urllib.request.urlopen(req, timeout=90) as resp:
                data = resp.read()
            with open(path, "wb") as fh:
                fh.write(data)
            return
        except Exception as exc:  # transient network error -> retry
            last = exc
            time.sleep(1.5 * (attempt + 1))
    raise last


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(SAMPLES_DIR, exist_ok=True)
    class_names = json.load(open(CLASS_NAMES_PATH, encoding="utf-8"))

    rows = []
    for label in TEST_CLASSES:
        label_id = class_names.index(label)
        where = urllib.parse.quote(f'"label"={label_id}')
        url = f"{API}/filter?dataset={DATASET}&config=default&split={SPLIT}&where={where}&offset=0&length=2"
        data = _get_json(url)
        for i, item in enumerate(data["rows"]):
            img_url = item["row"]["image"]["src"]
            filename = f"{label}_{i + 1}.jpg"
            path = os.path.join(OUT_DIR, filename)
            if not os.path.isfile(path):
                _download(img_url, path)
            rows.append({"file": filename, "label": label, "source": "Food-101 validation (ethz/food101)"})
            if label in DEMO_SAMPLES and i == 0:
                demo_path = os.path.join(SAMPLES_DIR, DEMO_SAMPLES[label])
                if not os.path.isfile(demo_path):
                    _download(img_url, demo_path)
        print(f"{label}: 2 photos")

    with open(os.path.join(OUT_DIR, "labels.csv"), "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["file", "label", "source"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} labelled photos in data/own_photos")


if __name__ == "__main__":
    main()
