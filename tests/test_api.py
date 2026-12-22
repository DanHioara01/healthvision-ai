"""End-to-end verification tests for HealthVision AI (SQLite catalog + AI model + API)."""

import io
import os
import sys
import tempfile
import unittest

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

import database.db as db  # noqa: E402
from backend.app import app  # noqa: E402
from database.seed import load_food101_nutrition, seed_foods  # noqa: E402

SAMPLES_DIR = os.path.join(ROOT_DIR, "frontend", "static", "samples")


class HealthVisionTestCase(unittest.TestCase):
    def setUp(self):
        # Isolated temporary database so the workspace healthvision.db is not touched
        self.tmp_fd, self.tmp_db_path = tempfile.mkstemp(suffix=".db")
        os.close(self.tmp_fd)
        self._orig_db_path = db.DB_PATH
        db.DB_PATH = self.tmp_db_path
        db.init_db()
        seed_foods()
        self.client = app.test_client()

    def tearDown(self):
        db.DB_PATH = self._orig_db_path
        if os.path.exists(self.tmp_db_path):
            os.remove(self.tmp_db_path)

    def _sample(self, name: str) -> bytes:
        with open(os.path.join(SAMPLES_DIR, name), "rb") as fh:
            return fh.read()

    # ------------------------------------------------------------ Sarcina 9: database
    def test_database_has_101_food101_classes_and_empty_history(self):
        conn = db.get_connection()
        try:
            for table in ("Utilizatori", "Jurnal_Zilnic", "Consum_Apa"):
                count = conn.execute(f"SELECT COUNT(*) AS c FROM {table}").fetchone()["c"]
                self.assertEqual(count, 0, f"Expected {table} to start empty")
            foods = conn.execute("SELECT COUNT(*) AS c FROM Alimente").fetchone()["c"]
            self.assertEqual(foods, 101, "Alimente must hold the 101 Food-101 classes")
        finally:
            conn.close()

        # Seeding twice does not duplicate rows
        self.assertEqual(seed_foods(), 0)

        dash = self.client.get("/api/dashboard").get_json()
        self.assertEqual(dash["summary"]["calories"], 0)
        self.assertEqual(dash["summary"]["entries"], [])

    def test_nutrition_per_100g_matches_source_json(self):
        meta = load_food101_nutrition()
        foods = self.client.get("/api/foods").get_json()["foods"]
        self.assertEqual(len(foods), 101)
        by_label = {f["eticheta_ai"]: f for f in foods}
        for label, info in meta.items():
            self.assertIn(label, by_label)
            row = by_label[label]
            self.assertEqual(row["calorii_100g"], float(info["kcal"]))
            self.assertEqual(row["proteine_100g"], float(info["protein"]))
            self.assertEqual(row["carbohidrati_100g"], float(info["carbs"]))
            self.assertEqual(row["grasimi_100g"], float(info["fat"]))

    # ------------------------------------------------------------ Sarcina 8: /predict
    def test_predict_returns_top3_with_threshold_decision(self):
        res = self.client.post(
            "/predict",
            data={"image": (io.BytesIO(self._sample("pizza_sample.jpg")), "pizza_sample.jpg")},
            content_type="multipart/form-data",
        )
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(len(data["top3"]), 3)
        self.assertEqual([t["rank"] for t in data["top3"]], [1, 2, 3])
        # confidences are sorted and in percent
        confs = [t["confidence"] for t in data["top3"]]
        self.assertEqual(confs, sorted(confs, reverse=True))
        self.assertTrue(all(0 <= c <= 100 for c in confs))
        self.assertIn("threshold", data)
        self.assertEqual(data["accepted"], confs[0] >= data["threshold"])
        self.assertEqual(data["predicted_class"], data["top3"][0]["class"])
        # SQLite nutrition is joined for the predicted class
        self.assertIsNotNone(data["nutrition"])
        food = data["nutrition"]
        expected_kcal = food["calorii_100g"] * food["estimated_grams"] / 100.0
        self.assertAlmostEqual(food["estimated_kcal"], round(expected_kcal), delta=1)

    def test_predict_rejects_missing_image(self):
        res = self.client.post("/predict", json={})
        self.assertEqual(res.status_code, 400)

    def test_low_confidence_sets_warning_and_is_not_accepted(self):
        # An 8-bit white noise image is not a food photo, so the model is unsure.
        from PIL import Image
        import random

        rnd = random.Random(7)
        img = Image.new("RGB", (160, 160))
        img.putdata([(rnd.randint(0, 255), rnd.randint(0, 255), rnd.randint(0, 255)) for _ in range(160 * 160)])
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        res = self.client.post(
            "/predict",
            data={"image": (io.BytesIO(buf.getvalue()), "noise.jpg")},
            content_type="multipart/form-data",
        )
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        if data["confidence"] < data["threshold"]:
            self.assertFalse(data["accepted"])
            self.assertIsNotNone(data["warning"])

    # ------------------------------------------------------------ Sarcina 9: scan -> journal -> statistics
    def test_scan_save_keeps_confidence_and_computes_nutrition(self):
        scan_res = self.client.post("/api/scan", json={"sample": "pancakes_sample.jpg"})
        self.assertEqual(scan_res.status_code, 200)
        scan = scan_res.get_json()
        self.assertTrue(scan["found_in_db"])
        self.assertEqual(scan["predicted_food"], "Pancakes")
        food = scan["food"]
        self.assertEqual(food["nume"], "Pancakes")

        grams = 200
        entry = self.client.post(
            "/api/journal",
            json={
                "id_aliment": food["id"],
                "gramaj_portie": grams,
                "masa": "Breakfast",
                "incredere": scan["confidence"],
                "model_ai": scan["engine"],
            },
        )
        self.assertEqual(entry.status_code, 201)

        dash = self.client.get("/api/dashboard").get_json()
        entries = dash["summary"]["entries"]
        self.assertEqual(len(entries), 1)
        # Confidence is stored with the record
        self.assertEqual(entries[0]["confidence"], scan["confidence"])
        self.assertIn("Food-101", entries[0]["model"])
        # Calculation check: value per 100 g x grams / 100
        factor = grams / 100.0
        self.assertEqual(entries[0]["calories"], round(food["calorii_100g"] * factor))
        self.assertAlmostEqual(entries[0]["proteins"], round(food["proteine_100g"] * factor, 1), places=1)
        self.assertAlmostEqual(entries[0]["carbs"], round(food["carbohidrati_100g"] * factor, 1), places=1)
        self.assertAlmostEqual(entries[0]["fats"], round(food["grasimi_100g"] * factor, 1), places=1)
        self.assertEqual(dash["summary"]["calories"], entries[0]["calories"])

        # Daily statistics keep the average model confidence
        stats = self.client.get("/api/statistics?period=weekly").get_json()
        self.assertEqual(len(stats["history"]), 1)
        self.assertEqual(stats["history"][0]["avg_confidence"], scan["confidence"])
        self.assertEqual(stats["history"][0]["Breakfast"], entries[0]["calories"])

        # Delete the entry
        del_res = self.client.delete(f"/api/journal/{entries[0]['id']}")
        self.assertEqual(del_res.status_code, 200)
        self.assertEqual(self.client.get("/api/dashboard").get_json()["summary"]["entries"], [])

    def test_manual_entry_has_no_confidence(self):
        food = self.client.get("/api/foods?q=pizza").get_json()["foods"][0]
        res = self.client.post("/api/journal", json={"id_aliment": food["id"], "gramaj_portie": 100, "masa": "Lunch"})
        self.assertEqual(res.status_code, 201)
        entry = self.client.get("/api/dashboard").get_json()["summary"]["entries"][0]
        self.assertIsNone(entry["confidence"])

    def test_water_and_profile_and_chat(self):
        water_res = self.client.post("/api/water", json={"delta_ml": 250})
        self.assertEqual(water_res.get_json()["water_ml"], 250)
        chat = self.client.post("/api/chat", json={"message": "Cat am voie sa mananc azi?"})
        self.assertEqual(chat.status_code, 200)
        self.assertTrue(len(chat.get_json()["reply"]) > 10)

    def test_health_reports_model_engine(self):
        data = self.client.get("/api/health").get_json()
        self.assertEqual(data["status"], "ok")
        self.assertIn("confidence_threshold", data)
        self.assertTrue(data["ai_engine"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
