"""
Nutrition catalog seeder for HealthVision AI (Sarcina 9).

Loads the 101 Food-101 classes and their per-100g nutrition values from
`model/nutrition_101.json` and inserts the missing rows into the `Alimente`
table. Running the seeder twice does not duplicate rows.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict

from database.db import get_connection, init_db

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NUTRITION_PATH = os.path.join(ROOT_DIR, "model", "nutrition_101.json")
CLASS_NAMES_PATH = os.path.join(ROOT_DIR, "model", "class_names.json")


def load_class_names() -> list[str]:
    """Return the 101 Food-101 labels in model output order."""
    with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)


def load_food101_nutrition() -> Dict[str, Dict[str, Any]]:
    """Return {food101_label: {name, category, kcal, protein, carbs, fat, portion}}."""
    with open(NUTRITION_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)["foods"]


def seed_foods() -> int:
    """Insert the 101 Food-101 foods that are missing from `Alimente`. Returns rows added."""
    nutrition = load_food101_nutrition()
    conn = get_connection()
    try:
        existing = {
            r["eticheta_ai"].lower()
            for r in conn.execute("SELECT eticheta_ai FROM Alimente").fetchall()
        }
        added = 0
        for label, info in nutrition.items():
            if label.lower() in existing:
                continue
            conn.execute(
                """
                INSERT INTO Alimente (nume, eticheta_ai, calorii_100g, proteine_100g,
                                      carbohidrati_100g, grasimi_100g, categorie, imagine)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    info["name"],
                    label,
                    float(info["kcal"]),
                    float(info["protein"]),
                    float(info["carbs"]),
                    float(info["fat"]),
                    info.get("category", "General"),
                    "",
                ),
            )
            added += 1
        conn.commit()
        return added
    finally:
        conn.close()


if __name__ == "__main__":
    init_db()
    count = seed_foods()
    print(f"Nutrition catalog ready: {count} new foods inserted (total catalog: 101 classes).")
