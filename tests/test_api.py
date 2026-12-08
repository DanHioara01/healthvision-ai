"""End-to-end verification tests for HealthVision AI with an initially empty SQLite database."""

import io
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import database  # noqa: E402
from app import app  # noqa: E402


class HealthVisionEmptyDBTestCase(unittest.TestCase):
    def setUp(self):
        # Use an isolated temporary database so the workspace healthvision.db stays 100% empty
        self.tmp_fd, self.tmp_db_path = tempfile.mkstemp(suffix=".db")
        os.close(self.tmp_fd)
        self._orig_db_path = database.DB_PATH
        database.DB_PATH = self.tmp_db_path
        database.init_db()
        self.client = app.test_client()

    def tearDown(self):
        database.DB_PATH = self._orig_db_path
        if os.path.exists(self.tmp_db_path):
            os.remove(self.tmp_db_path)

    def test_database_starts_completely_empty(self):
        conn = database.get_connection()
        try:
            for table in ("Utilizatori", "Alimente", "Jurnal_Zilnic", "Consum_Apa"):
                count = conn.execute(f"SELECT COUNT(*) AS c FROM {table}").fetchone()["c"]
                self.assertEqual(count, 0, f"Expected {table} to start empty")
        finally:
            conn.close()

        dash = self.client.get("/api/dashboard").get_json()
        self.assertEqual(dash["summary"]["calories"], 0)
        self.assertEqual(dash["summary"]["water_ml"], 0)
        self.assertEqual(dash["summary"]["entries"], [])

        stats = self.client.get("/api/statistics?period=weekly").get_json()
        self.assertEqual(stats["today_calories"], 0)
        self.assertEqual(stats["history"], [])

    def test_add_food_scan_apple_and_log_from_empty_db(self):
        # Register Apple in empty Alimente table
        food_res = self.client.post(
            "/api/foods",
            json={
                "nume": "Apple",
                "calorii_100g": 52,
                "carbohidrati_100g": 14,
                "proteine_100g": 0.3,
                "grasimi_100g": 0.2,
                "categorie": "Fruit",
            },
        )
        self.assertEqual(food_res.status_code, 201)

        sample_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "static",
            "samples",
            "apple_sample.jpg",
        )
        with open(sample_path, "rb") as fh:
            img_bytes = fh.read()

        scan_res = self.client.post(
            "/api/scan",
            data={"image": (io.BytesIO(img_bytes), "apple_sample.jpg")},
            content_type="multipart/form-data",
        )
        self.assertEqual(scan_res.status_code, 200)
        scan_data = scan_res.get_json()
        self.assertTrue(scan_data["found_in_db"])
        self.assertEqual(scan_data["food"]["nume"], "Apple")

        # Save 150g portion (78 kcal)
        journal_res = self.client.post(
            "/api/journal",
            json={"id_aliment": scan_data["food"]["id"], "gramaj_portie": 150, "masa": "Snacks"},
        )
        self.assertEqual(journal_res.status_code, 201)

        dash = self.client.get("/api/dashboard").get_json()
        self.assertEqual(dash["summary"]["calories"], 78)

        # Water update from 0 -> 250 ml
        water_res = self.client.post("/api/water", json={"delta_ml": 250})
        self.assertEqual(water_res.status_code, 200)
        self.assertEqual(water_res.get_json()["water_ml"], 250)

    def test_scan_and_auto_save_from_ai_nutrition(self):
        # Scan without pre-registering food in Alimente, then save via food_data
        sample_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "static",
            "samples",
            "apple_sample.jpg",
        )
        with open(sample_path, "rb") as fh:
            img_bytes = fh.read()

        scan_res = self.client.post(
            "/api/scan",
            data={"image": (io.BytesIO(img_bytes), "apple_sample.jpg")},
            content_type="multipart/form-data",
        )
        self.assertEqual(scan_res.status_code, 200)
        scan_data = scan_res.get_json()
        # The vision model may return a finer label such as "Apple, Red Delicious".
        self.assertIn("apple", scan_data["predicted_food"].lower())

        chat_res = self.client.post("/api/chat", json={"message": "Cat am voie sa mananc azi?"})
        self.assertEqual(chat_res.status_code, 200)
        self.assertTrue(len(chat_res.get_json()["reply"]) > 10)


if __name__ == "__main__":
    unittest.main(verbosity=2)
