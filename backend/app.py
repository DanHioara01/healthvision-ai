"""
HealthVision AI - Flask REST API & Web Application Server.

Endpoints:
- GET  /                    -> Serves the mobile-first HealthVision AI web app
- GET  /api/health          -> Health & AI model status check
- POST /predict             -> MobileNetV2 Food-101 model: top 3 predictions + confidence threshold + nutrition
- GET  /api/dashboard       -> Daily summary, macros, water intake, planned meals, and logs
- POST /api/water           -> Adjust or set daily water intake
- GET  /api/foods           -> List / search `Alimente` table (101 Food-101 classes)
- POST /api/foods           -> Add a custom food to `Alimente`
- POST /api/scan            -> App-facing scan: model predictions + SQLite nutrition + fallbacks
- POST /api/journal         -> Save a scanned or manual meal entry into `Jurnal_Zilnic` (keeps model confidence)
- DELETE /api/journal/<id>  -> Remove a journal entry
- GET  /api/statistics      -> Weekly & Yearly analytics + chronological daily meal breakdown
- GET/PUT /api/profile      -> Read or update `Utilizatori` nutrition targets
- POST /api/chat            -> Contextual AI nutrition assistant using live SQLite logs
"""

from __future__ import annotations

import os
import threading
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

from flask import Flask, jsonify, render_template, request, send_from_directory

from backend.assets import generate_all
from backend.classifier import CONFIDENCE_THRESHOLD, get_classifier, load_food_metadata
from backend.groq_client import GROQ_CHAT_MODEL, chat_nutrition_coach, is_groq_configured
from database.db import get_connection, init_db
from database.seed import seed_foods

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRONTEND_DIR = os.path.join(ROOT_DIR, "frontend")

app = Flask(
    __name__,
    static_folder=os.path.join(FRONTEND_DIR, "static"),
    template_folder=os.path.join(FRONTEND_DIR, "templates"),
)
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024  # 12 MB upload limit

MEAL_TARGETS = {
    "Breakfast": {"recommended_kcal": 450, "subtitle": "Energizing start", "image": "/static/images/meal_breakfast.png"},
    "Lunch": {"recommended_kcal": 700, "subtitle": "Balanced midday fuel", "image": "/static/images/meal_lunch.png"},
    "Dinner": {"recommended_kcal": 600, "subtitle": "Light & restorative", "image": "/static/images/meal_dinner.png"},
    "Snacks": {"recommended_kcal": 250, "subtitle": "Mindful bites", "image": "/static/images/meal_snacks.png"},
}


def _warm_up_model() -> None:
    """Load the food recognition model in the background so the first scan is fast."""
    try:
        get_classifier()
    except Exception as exc:  # never block the app because of the model
        print(f"[classifier] warm-up skipped: {exc}")


def _bootstrap() -> None:
    init_db()
    seed_foods()  # 101 Food-101 classes with nutrition per 100 g (Sarcina 9)
    if not os.path.exists(os.path.join(app.static_folder, "images", "meal_breakfast.png")):
        generate_all()
    if not os.environ.get("HV_NO_WARMUP"):
        threading.Thread(target=_warm_up_model, daemon=True).start()


_bootstrap()


DEFAULT_USER = {
    "id": None,
    "nume": "Guest User",
    "email": "user@healthvision.ai",
    "tinta_calorii": 2000,
    "tinta_carbohidrati": 250,
    "tinta_proteine": 140,
    "tinta_grasimi": 65,
    "tinta_apa_ml": 2000,
    "obiectiv": "Balanced Nutrition",
}


def _get_active_user(conn, create_if_missing: bool = False) -> Dict[str, Any]:
    row = conn.execute("SELECT * FROM Utilizatori ORDER BY id ASC LIMIT 1").fetchone()
    if row:
        return dict(row)
    if not create_if_missing:
        return dict(DEFAULT_USER)
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO Utilizatori (nume, email, tinta_calorii, tinta_carbohidrati, tinta_proteine, tinta_grasimi, tinta_apa_ml, obiectiv)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        RETURNING id
        """,
        (
            DEFAULT_USER["nume"],
            DEFAULT_USER["email"],
            DEFAULT_USER["tinta_calorii"],
            DEFAULT_USER["tinta_carbohidrati"],
            DEFAULT_USER["tinta_proteine"],
            DEFAULT_USER["tinta_grasimi"],
            DEFAULT_USER["tinta_apa_ml"],
            DEFAULT_USER["obiectiv"],
        ),
    )
    new_id = cur.fetchone()["id"]
    conn.commit()
    created = conn.execute("SELECT * FROM Utilizatori WHERE id = ?", (new_id,)).fetchone()
    return dict(created)


def _compute_day_totals(conn, user_id: int | None, target_date: str) -> Dict[str, Any]:
    if user_id is None:
        return {
            "date": target_date,
            "calories": 0,
            "carbs": 0.0,
            "proteins": 0.0,
            "fats": 0.0,
            "water_ml": 0,
            "meals_kcal": {m: 0 for m in MEAL_TARGETS},
            "entries": [],
        }
    rows = conn.execute(
        """
        SELECT
            j.id AS log_id,
            j.gramaj_portie,
            j.masa,
            j.data,
            j.incredere,
            j.model_ai,
            j.creat_la,
            a.id AS food_id,
            a.nume AS food_name,
            a.calorii_100g,
            a.proteine_100g,
            a.carbohidrati_100g,
            a.grasimi_100g,
            a.categorie
        FROM Jurnal_Zilnic j
        JOIN Alimente a ON a.id = j.id_aliment
        WHERE j.id_utilizator = ? AND j.data = ?
        ORDER BY j.id DESC
        """,
        (user_id, target_date),
    ).fetchall()

    total_kcal = 0.0
    total_carbs = 0.0
    total_proteins = 0.0
    total_fats = 0.0
    meals_kcal = {m: 0.0 for m in MEAL_TARGETS}
    entries: List[Dict[str, Any]] = []

    for r in rows:
        factor = float(r["gramaj_portie"]) / 100.0
        kcal = round(r["calorii_100g"] * factor, 1)
        carbs = round(r["carbohidrati_100g"] * factor, 1)
        proteins = round(r["proteine_100g"] * factor, 1)
        fats = round(r["grasimi_100g"] * factor, 1)

        total_kcal += kcal
        total_carbs += carbs
        total_proteins += proteins
        total_fats += fats
        if r["masa"] in meals_kcal:
            meals_kcal[r["masa"]] += kcal

        entries.append(
            {
                "id": r["log_id"],
                "food_id": r["food_id"],
                "food_name": r["food_name"],
                "grams": round(r["gramaj_portie"], 1),
                "meal": r["masa"],
                "calories": round(kcal),
                "carbs": carbs,
                "proteins": proteins,
                "fats": fats,
                "category": r["categorie"],
                # Confidence of the model for this record (None for manual entries).
                "confidence": round(r["incredere"], 1) if r["incredere"] is not None else None,
                "model": r["model_ai"] or "",
            }
        )

    water_row = conn.execute(
        "SELECT cantitate_ml FROM Consum_Apa WHERE id_utilizator = ? AND data = ?",
        (user_id, target_date),
    ).fetchone()
    water_ml = int(water_row["cantitate_ml"]) if water_row else 0

    return {
        "date": target_date,
        "calories": round(total_kcal),
        "carbs": round(total_carbs, 1),
        "proteins": round(total_proteins, 1),
        "fats": round(total_fats, 1),
        "water_ml": water_ml,
        "meals_kcal": {k: round(v) for k, v in meals_kcal.items()},
        "entries": entries,
    }


def _read_upload() -> Tuple[Optional[bytes], str]:
    """Read the image from a multipart upload (`image`) or from a JSON `sample` name."""
    if "image" in request.files and request.files["image"].filename:
        file_storage = request.files["image"]
        return file_storage.read(), file_storage.filename or ""
    if request.is_json:
        payload = request.get_json(silent=True) or {}
        sample_name = os.path.basename(payload.get("sample", ""))
        sample_path = os.path.join(app.static_folder, "samples", sample_name)
        if sample_name and os.path.isfile(sample_path):
            with open(sample_path, "rb") as fh:
                return fh.read(), sample_name
    return None, ""


def _food_lookup(conn) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Return (by_food101_label, by_lowercase_name) lookup maps from `Alimente`."""
    foods = conn.execute("SELECT * FROM Alimente ORDER BY nume ASC").fetchall()
    by_label: Dict[str, Dict[str, Any]] = {}
    by_name: Dict[str, Dict[str, Any]] = {}
    for r in foods:
        row = dict(r)
        by_label[(row.get("eticheta_ai") or "").lower()] = row
        by_name[(row.get("nume") or "").lower()] = row
    return by_label, by_name


def _run_prediction(image_bytes: bytes, filename_hint: str) -> Dict[str, Any]:
    """
    Run the MobileNetV2 Food-101 model and join the top 3 with the SQLite
    nutrition catalog. Shared by `/predict` and `/api/scan`.
    """
    conn = get_connection()
    try:
        by_label, by_name = _food_lookup(conn)
        classifier = get_classifier()
        prediction = classifier.classify(
            image_bytes=image_bytes,
            available_foods=list(by_name.keys()),
            filename_hint=filename_hint,
        )

        top3: List[Dict[str, Any]] = []
        for alt in prediction.get("top3", []):
            food = by_label.get(alt["class"].lower()) or by_name.get(alt["food_name"].lower())
            top3.append({**alt, "in_db": food is not None, "food": food})

        primary = top3[0] if top3 else {"class": "", "food_name": "", "confidence": 0.0, "food": None}
        primary_food = primary.get("food")
        meta = load_food_metadata().get(primary["class"], {})
        estimated_grams = int(meta.get("portion") or prediction.get("estimated_grams") or 100)

        nutrition = None
        if primary_food:
            factor = estimated_grams / 100.0
            nutrition = {
                "food_id": primary_food["id"],
                "nume": primary_food["nume"],
                "categorie": primary_food["categorie"],
                "calorii_100g": primary_food["calorii_100g"],
                "proteine_100g": primary_food["proteine_100g"],
                "carbohidrati_100g": primary_food["carbohidrati_100g"],
                "grasimi_100g": primary_food["grasimi_100g"],
                "estimated_grams": estimated_grams,
                "estimated_kcal": round(primary_food["calorii_100g"] * factor),
                "estimated_proteine": round(primary_food["proteine_100g"] * factor, 1),
                "estimated_carbohidrati": round(primary_food["carbohidrati_100g"] * factor, 1),
                "estimated_grasimi": round(primary_food["grasimi_100g"] * factor, 1),
            }

        return {
            "engine": prediction["engine"],
            "model": prediction.get("model", ""),
            "predicted_food": prediction["predicted_food"],
            "predicted_class": prediction.get("predicted_class", ""),
            "raw_label": prediction.get("raw_label", ""),
            "ai_nutrition": prediction.get("ai_nutrition"),
            "confidence": prediction["confidence"],
            "accepted": bool(prediction.get("accepted", False)),
            "threshold": prediction.get("threshold", CONFIDENCE_THRESHOLD),
            "warning": prediction.get("warning"),
            "estimated_grams": estimated_grams,
            "food": primary_food,
            "found_in_db": primary_food is not None,
            "nutrition": nutrition,
            "top3": top3,
            "latency_ms": prediction.get("latency_ms", 0),
        }
    finally:
        conn.close()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/manifest.webmanifest")
def web_manifest():
    """Serve the PWA manifest with the correct MIME type on every platform."""
    resp = send_from_directory(
        app.static_folder, "manifest.webmanifest", mimetype="application/manifest+json"
    )
    resp.headers["Cache-Control"] = "public, max-age=3600"
    return resp


@app.route("/sw.js")
def service_worker():
    """Serve the service worker from the root so its scope covers the whole app."""
    resp = send_from_directory(app.static_folder, "sw.js", mimetype="application/javascript")
    resp.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    resp.headers["Service-Worker-Allowed"] = "/"
    return resp


@app.route("/api/health", methods=["GET"])
def api_health():
    clf = get_classifier()
    return jsonify(
        {
            "status": "ok",
            "ai_engine": clf.engine_name,
            "model_backend": clf.backend,
            "model_name": clf.model_name,
            "local_model_ready": clf.is_local_model_ready(),
            "confidence_threshold": CONFIDENCE_THRESHOLD,
            "groq_enabled": is_groq_configured(),
            "chat_model": GROQ_CHAT_MODEL,
            "today": date.today().isoformat(),
        }
    )


@app.route("/predict", methods=["POST"])
def predict():
    """
    Sarcina 8: model endpoint. Accepts a multipart `image` (or JSON `sample`)
    and returns the top 3 Food-101 predictions with a confidence threshold,
    plus the nutrition values of the best class from SQLite.
    """
    image_bytes, filename_hint = _read_upload()
    if not image_bytes:
        return jsonify({"error": "Please upload a food image or choose a sample photo."}), 400

    result = _run_prediction(image_bytes, filename_hint)
    top3 = [
        {
            "rank": t["rank"],
            "class": t["class"],
            "food_name": t["food_name"],
            "confidence": t["confidence"],
            "in_db": t["in_db"],
        }
        for t in result["top3"]
    ]
    return jsonify(
        {
            "engine": result["engine"],
            "model": result["model"],
            "threshold": result["threshold"],
            "accepted": result["accepted"],
            "warning": result["warning"],
            "predicted_class": result["predicted_class"],
            "predicted_food": result["predicted_food"],
            "confidence": result["confidence"],
            "top3": top3,
            "nutrition": result["nutrition"],
            "latency_ms": result["latency_ms"],
        }
    )


@app.route("/api/dashboard", methods=["GET"])
def api_dashboard():
    target_date = request.args.get("date") or date.today().isoformat()
    conn = get_connection()
    try:
        user = _get_active_user(conn)
        totals = _compute_day_totals(conn, user["id"], target_date)

        # Scale meal calorie recommendations proportionally to user's daily calorie target
        base_sum = sum(m["recommended_kcal"] for m in MEAL_TARGETS.values())
        scale = user["tinta_calorii"] / base_sum if base_sum else 1.0

        planned_meals = []
        for meal_name, meta in MEAL_TARGETS.items():
            planned_meals.append(
                {
                    "meal": meal_name,
                    "recommended_kcal": round(meta["recommended_kcal"] * scale),
                    "logged_kcal": totals["meals_kcal"].get(meal_name, 0),
                    "subtitle": meta["subtitle"],
                    "image": meta["image"],
                }
            )

        notifications = []
        remaining_kcal = user["tinta_calorii"] - totals["calories"]
        if totals["water_ml"] < user["tinta_apa_ml"]:
            notifications.append(
                {
                    "id": "water",
                    "type": "warm",
                    "title": "Hydration reminder",
                    "message": f"Drink {user['tinta_apa_ml'] - totals['water_ml']} ml more to hit your daily water goal.",
                }
            )
        if remaining_kcal > 0:
            notifications.append(
                {
                    "id": "kcal",
                    "type": "teal",
                    "title": "Daily calorie budget",
                    "message": f"You have {remaining_kcal} kcal remaining today. Try scanning your next meal!",
                }
            )
        else:
            notifications.append(
                {
                    "id": "kcal_over",
                    "type": "warm",
                    "title": "Calorie target reached",
                    "message": "You have reached your daily calorie target. Choose lighter snacks if hungry.",
                }
            )

        return jsonify(
            {
                "user": user,
                "summary": totals,
                "planned_meals": planned_meals,
                "notifications": notifications,
            }
        )
    finally:
        conn.close()


@app.route("/api/water", methods=["POST"])
def api_water():
    payload = request.get_json(silent=True) or {}
    target_date = payload.get("date") or date.today().isoformat()
    delta_ml = payload.get("delta_ml")
    set_ml = payload.get("cantitate_ml")

    conn = get_connection()
    try:
        user = _get_active_user(conn, create_if_missing=True)
        row = conn.execute(
            "SELECT cantitate_ml FROM Consum_Apa WHERE id_utilizator = ? AND data = ?",
            (user["id"], target_date),
        ).fetchone()
        current = int(row["cantitate_ml"]) if row else 0

        if set_ml is not None:
            new_val = max(0, min(6000, int(set_ml)))
        else:
            step = int(delta_ml) if delta_ml is not None else 250
            new_val = max(0, min(6000, current + step))

        conn.execute(
            """
            INSERT INTO Consum_Apa (id_utilizator, cantitate_ml, data)
            VALUES (?, ?, ?)
            ON CONFLICT(id_utilizator, data) DO UPDATE SET cantitate_ml = excluded.cantitate_ml
            """,
            (user["id"], new_val, target_date),
        )
        conn.commit()
        return jsonify({"date": target_date, "water_ml": new_val, "target_ml": user["tinta_apa_ml"]})
    finally:
        conn.close()


@app.route("/api/foods", methods=["GET", "POST"])
def api_foods():
    conn = get_connection()
    try:
        if request.method == "GET":
            q = (request.args.get("q") or "").strip().lower()
            if q:
                rows = conn.execute(
                    """
                    SELECT * FROM Alimente
                    WHERE LOWER(nume) LIKE ? OR LOWER(categorie) LIKE ? OR LOWER(eticheta_ai) LIKE ?
                    ORDER BY nume ASC
                    """,
                    (f"%{q}%", f"%{q}%", f"%{q}%"),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM Alimente ORDER BY nume ASC").fetchall()
            return jsonify({"foods": [dict(r) for r in rows], "total": len(rows)})

        payload = request.get_json(silent=True) or {}
        name = (payload.get("nume") or "").strip()
        if not name:
            return jsonify({"error": "Food name is required."}), 400

        cal = float(payload.get("calorii_100g", 0))
        prot = float(payload.get("proteine_100g", 0))
        carbs = float(payload.get("carbohidrati_100g", 0))
        fats = float(payload.get("grasimi_100g", 0))
        cat = (payload.get("categorie") or "Custom").strip()
        label = (payload.get("eticheta_ai") or name).strip().lower().replace(" ", "_")

        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO Alimente (nume, eticheta_ai, calorii_100g, proteine_100g, carbohidrati_100g, grasimi_100g, categorie)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            RETURNING id
            """,
            (name, label, cal, prot, carbs, fats, cat),
        )
        new_id = cur.fetchone()["id"]
        conn.commit()
        created = conn.execute("SELECT * FROM Alimente WHERE id = ?", (new_id,)).fetchone()
        return jsonify({"food": dict(created)}), 201
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400
    finally:
        conn.close()


@app.route("/api/scan", methods=["POST"])
def api_scan():
    """
    App-facing scan endpoint: accepts an uploaded image (`image`) or a `sample`
    name, runs the MobileNetV2 Food-101 model, looks up the nutrition values
    in SQLite and returns the prediction with the top 3 alternatives.
    """
    image_bytes, filename_hint = _read_upload()
    if not image_bytes:
        return jsonify({"error": "Please upload a food image or choose a sample photo."}), 400

    result = _run_prediction(image_bytes, filename_hint)
    top3 = [
        {
            "rank": t["rank"],
            "class": t["class"],
            "food_name": t["food_name"],
            "confidence": t["confidence"],
            "food": t["food"],
        }
        for t in result["top3"]
        if t["food"] is not None
    ]

    # Nutrition fields in the app shape when the class is not in SQLite at all.
    ai_nutrition = None
    if not result["food"]:
        meta = load_food_metadata().get(result["predicted_class"], {})
        if meta:
            ai_nutrition = {
                "nume": meta["name"],
                "categorie": meta.get("category", "Food"),
                "calorii_100g": meta["kcal"],
                "proteine_100g": meta["protein"],
                "carbohidrati_100g": meta["carbs"],
                "grasimi_100g": meta["fat"],
            }
        elif result.get("ai_nutrition"):
            # Food outside Food-101 (apple, banana): use the vision model's estimate.
            ai_nutrition = result["ai_nutrition"]

    return jsonify(
        {
            "engine": result["engine"],
            "model": result["model"],
            "predicted_food": result["predicted_food"],
            "predicted_class": result["predicted_class"],
            "found_in_db": result["found_in_db"],
            "confidence": result["confidence"],
            "accepted": result["accepted"],
            "threshold": result["threshold"],
            "warning": result["warning"],
            "estimated_grams": result["estimated_grams"],
            "raw_label": result["raw_label"],
            "food": result["food"],
            "ai_nutrition": ai_nutrition,
            "alternatives": [{"confidence": t["confidence"], "food": t["food"]} for t in top3],
            "top3": [
                {"rank": t["rank"], "class": t["class"], "food_name": t["food_name"], "confidence": t["confidence"]}
                for t in result["top3"]
            ],
            "latency_ms": result["latency_ms"],
        }
    )


@app.route("/api/journal", methods=["POST"])
def api_journal_add():
    payload = request.get_json(silent=True) or {}
    food_id = payload.get("id_aliment")
    food_data = payload.get("food_data")
    grams = float(payload.get("gramaj_portie", 100))
    meal = payload.get("masa", "Snacks")
    entry_date = payload.get("data") or date.today().isoformat()

    # Confidence of the AI model for this record (Sarcina 9). Manual entries keep NULL.
    confidence = payload.get("incredere", payload.get("confidence"))
    try:
        confidence = round(float(confidence), 1) if confidence is not None else None
        if confidence is not None:
            confidence = max(0.0, min(100.0, confidence))
    except (TypeError, ValueError):
        confidence = None
    model_ai = str(payload.get("model_ai") or payload.get("model") or "").strip()[:120]

    if meal not in MEAL_TARGETS:
        return jsonify({"error": "Invalid meal type."}), 400
    if grams <= 0 or (not food_id and not isinstance(food_data, dict)):
        return jsonify({"error": "Valid food ID or food data and portion weight (g) are required."}), 400

    conn = get_connection()
    try:
        user = _get_active_user(conn, create_if_missing=True)

        if not food_id and isinstance(food_data, dict):
            name = str(food_data.get("nume") or "").strip()
            if not name:
                return jsonify({"error": "Food name is required."}), 400
            existing = conn.execute(
                "SELECT id FROM Alimente WHERE LOWER(nume) = LOWER(?)", (name,)
            ).fetchone()
            if existing:
                food_id = existing["id"]
            else:
                cur_food = conn.cursor()
                cur_food.execute(
                    """
                    INSERT INTO Alimente (nume, eticheta_ai, calorii_100g, proteine_100g, carbohidrati_100g, grasimi_100g, categorie)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    RETURNING id
                    """,
                    (
                        name,
                        name.lower().replace(" ", "_"),
                        float(food_data.get("calorii_100g", 0)),
                        float(food_data.get("proteine_100g", 0)),
                        float(food_data.get("carbohidrati_100g", 0)),
                        float(food_data.get("grasimi_100g", 0)),
                        str(food_data.get("categorie") or "AI Scanned").strip(),
                    ),
                )
                food_id = cur_food.fetchone()["id"]

        food = conn.execute("SELECT * FROM Alimente WHERE id = ?", (int(food_id),)).fetchone()
        if not food:
            return jsonify({"error": "Food item not found."}), 404

        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO Jurnal_Zilnic (id_utilizator, id_aliment, gramaj_portie, masa, data, incredere, model_ai)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            RETURNING id
            """,
            (user["id"], int(food_id), grams, meal, entry_date, confidence, model_ai),
        )
        entry_id = cur.fetchone()["id"]
        conn.commit()
        totals = _compute_day_totals(conn, user["id"], entry_date)
        return jsonify(
            {
                "message": "Meal entry saved.",
                "entry_id": entry_id,
                "id_aliment": int(food_id),
                "confidence": confidence,
                "summary": totals,
            }
        ), 201
    finally:
        conn.close()


@app.route("/api/journal/<int:entry_id>", methods=["DELETE"])
def api_journal_delete(entry_id: int):
    conn = get_connection()
    try:
        user = _get_active_user(conn)
        if user["id"] is not None:
            conn.execute(
                "DELETE FROM Jurnal_Zilnic WHERE id = ? AND id_utilizator = ?",
                (entry_id, user["id"]),
            )
            conn.commit()
        return jsonify({"deleted": True, "id": entry_id})
    finally:
        conn.close()


@app.route("/api/statistics", methods=["GET"])
def api_statistics():
    period = (request.args.get("period") or "weekly").lower()
    conn = get_connection()
    try:
        user = _get_active_user(conn)
        today = date.today()
        today_totals = _compute_day_totals(conn, user["id"], today.isoformat())

        # Fetch daily aggregates per meal
        rows = (
            conn.execute(
                """
                SELECT
                    j.data,
                    j.masa,
                    SUM((j.gramaj_portie / 100.0) * a.calorii_100g) AS kcal
                FROM Jurnal_Zilnic j
                JOIN Alimente a ON a.id = j.id_aliment
                WHERE j.id_utilizator = ?
                GROUP BY j.data, j.masa
                ORDER BY j.data DESC
                """,
                (user["id"],),
            ).fetchall()
            if user["id"] is not None
            else []
        )

        # Average model confidence per day (Sarcina 9: keep the confidence in history)
        conf_rows = (
            conn.execute(
                """
                SELECT data, AVG(incredere) AS avg_conf, COUNT(incredere) AS n
                FROM Jurnal_Zilnic
                WHERE id_utilizator = ? AND incredere IS NOT NULL
                GROUP BY data
                """,
                (user["id"],),
            ).fetchall()
            if user["id"] is not None
            else []
        )
        conf_map = {r["data"]: round(float(r["avg_conf"]), 1) for r in conf_rows}

        day_map: Dict[str, Dict[str, float]] = {}
        for r in rows:
            d_str = r["data"]
            if d_str not in day_map:
                day_map[d_str] = {"Breakfast": 0.0, "Lunch": 0.0, "Dinner": 0.0, "Snacks": 0.0, "total": 0.0}
            kcal = float(r["kcal"] or 0.0)
            day_map[d_str][r["masa"]] = round(kcal)
            day_map[d_str]["total"] += kcal

        # Weekly chart: last 7 days ending today
        weekly_series = []
        for offset in range(-6, 1):
            d = today + timedelta(days=offset)
            d_str = d.isoformat()
            total_day = round(day_map.get(d_str, {}).get("total", 0))
            weekly_series.append(
                {
                    "date": d_str,
                    "label": d.strftime("%a"),
                    "full_label": d.strftime("%a, %d %b %Y"),
                    "calories": total_day,
                    "is_today": offset == 0,
                }
            )

        # Yearly chart: 12 months of current year (daily average per logged day)
        month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        yearly_series = []
        for m_idx in range(1, 13):
            prefix = f"{today.year}-{m_idx:02d}-"
            month_days = [vals["total"] for d_str, vals in day_map.items() if d_str.startswith(prefix)]
            avg_kcal = round(sum(month_days) / len(month_days)) if month_days else 0
            yearly_series.append(
                {
                    "month": m_idx,
                    "label": month_names[m_idx - 1],
                    "calories": avg_kcal,
                    "is_current": m_idx == today.month,
                }
            )

        # Chronological history list (Details Summary)
        history_days = []
        for d_str in sorted(day_map.keys(), reverse=True)[:14]:
            dt = datetime.strptime(d_str, "%Y-%m-%d").date()
            meals = day_map[d_str]
            history_days.append(
                {
                    "date": d_str,
                    "display_date": dt.strftime("%a, %d %b %Y"),
                    "total_kcal": round(meals["total"]),
                    "Breakfast": round(meals["Breakfast"]),
                    "Lunch": round(meals["Lunch"]),
                    "Dinner": round(meals["Dinner"]),
                    "Snacks": round(meals["Snacks"]),
                    "avg_confidence": conf_map.get(d_str),
                }
            )

        series = yearly_series if period == "yearly" else weekly_series
        active_vals = [pt["calories"] for pt in series if pt["calories"] > 0]
        avg_calories = round(sum(active_vals) / len(active_vals)) if active_vals else 0

        return jsonify(
            {
                "period": period,
                "target_calories": user["tinta_calorii"],
                "today_calories": today_totals["calories"],
                "average_calories": avg_calories,
                "chart": series,
                "history": history_days,
            }
        )
    finally:
        conn.close()


@app.route("/api/profile", methods=["GET", "PUT"])
def api_profile():
    conn = get_connection()
    try:
        if request.method == "GET":
            user = _get_active_user(conn)
            return jsonify({"user": user})

        user = _get_active_user(conn, create_if_missing=True)

        payload = request.get_json(silent=True) or {}
        nume = (payload.get("nume") or user["nume"]).strip()
        obiectiv = (payload.get("obiectiv") or user["obiectiv"]).strip()
        tinta_calorii = max(1000, min(6000, int(payload.get("tinta_calorii", user["tinta_calorii"]))))
        tinta_carbs = max(20, min(800, int(payload.get("tinta_carbohidrati", user["tinta_carbohidrati"]))))
        tinta_prot = max(20, min(400, int(payload.get("tinta_proteine", user["tinta_proteine"]))))
        tinta_fats = max(15, min(300, int(payload.get("tinta_grasimi", user["tinta_grasimi"]))))
        tinta_apa = max(500, min(6000, int(payload.get("tinta_apa_ml", user["tinta_apa_ml"]))))

        conn.execute(
            """
            UPDATE Utilizatori
            SET nume = ?, obiectiv = ?, tinta_calorii = ?, tinta_carbohidrati = ?,
                tinta_proteine = ?, tinta_grasimi = ?, tinta_apa_ml = ?
            WHERE id = ?
            """,
            (nume, obiectiv, tinta_calorii, tinta_carbs, tinta_prot, tinta_fats, tinta_apa, user["id"]),
        )
        conn.commit()
        updated = _get_active_user(conn)
        return jsonify({"user": updated, "message": "Profile targets updated."})
    finally:
        conn.close()


@app.route("/api/chat", methods=["POST"])
def api_chat():
    """Context-aware AI nutrition coach grounded in the user's real SQLite daily totals."""
    payload = request.get_json(silent=True) or {}
    raw_message = (payload.get("message") or "").strip()
    history = payload.get("history") if isinstance(payload.get("history"), list) else []
    if not raw_message:
        return jsonify({"reply": "Ask me about your remaining calories, macro balance, hydration, or meal ideas for today."})

    conn = get_connection()
    try:
        user = _get_active_user(conn)
        today_str = date.today().isoformat()
        totals = _compute_day_totals(conn, user["id"], today_str)

        groq_reply = chat_nutrition_coach(
            message=raw_message,
            context={"user": user, "summary": totals},
            history=history,
        )
        if groq_reply is not None:
            return jsonify(groq_reply)

        message = raw_message.lower()
        rem_kcal = user["tinta_calorii"] - totals["calories"]
        rem_prot = round(user["tinta_proteine"] - totals["proteins"], 1)
        rem_water = max(0, user["tinta_apa_ml"] - totals["water_ml"])

        if any(w in message for w in ["water", "apa", "apă", "hydrat", "drink"]):
            reply = (
                f"You've logged {totals['water_ml']} ml out of your {user['tinta_apa_ml']} ml daily goal. "
                + (
                    f"Try drinking {rem_water} ml more spread across the rest of the day—a 250 ml glass before dinner helps digestion and satiety."
                    if rem_water > 0
                    else "Awesome job—you've already reached your hydration target for today!"
                )
            )
        elif any(w in message for w in ["protein", "proteine", "muscle", "macro"]):
            reply = (
                f"So far today: {totals['proteins']}g protein (target {user['tinta_proteine']}g), "
                f"{totals['carbs']}g carbs (target {user['tinta_carbohidrati']}g), and "
                f"{totals['fats']}g fats (target {user['tinta_grasimi']}g). "
                + (
                    f"To close your {max(0, rem_prot)}g protein gap cleanly, consider 180g Grilled Salmon (~36g protein) or 150g Greek Salad with extra feta."
                    if rem_prot > 10
                    else "Your protein intake is right on track!"
                )
            )
        elif any(w in message for w in ["dinner", "cina", "cină", "lunch", "breakfast", "eat", "meal", "suggest", "snack", "mănânc", "masa"]):
            if rem_kcal > 450:
                reply = (
                    f"You have {rem_kcal} kcal remaining today. A balanced option would be Grilled Salmon (180 g, ~374 kcal) "
                    f"with a Greek Salad (200 g, ~220 kcal) — about 594 kcal with high protein and healthy fats."
                )
            elif rem_kcal > 100:
                reply = (
                    f"You have {rem_kcal} kcal left in today's budget. A fresh fruit cup (~120 kcal) or a small frozen yogurt (150 g, ~190 kcal) "
                    f"is light and keeps you right inside your goal."
                )
            else:
                reply = (
                    f"You're at {totals['calories']} / {user['tinta_calorii']} kcal today. "
                    "If you're still hungry, opt for miso soup or herbal tea to stay comfortable without overshooting your budget."
                )
        else:
            reply = (
                f"Today's snapshot ({today_str}): {totals['calories']} / {user['tinta_calorii']} kcal consumed "
                f"({max(0, rem_kcal)} kcal remaining). Macros: {totals['carbs']}g carbs, {totals['proteins']}g protein, {totals['fats']}g fats. "
                f"Water: {totals['water_ml']} / {user['tinta_apa_ml']} ml. Ask me for dinner ideas, protein tips, or hydration advice!"
            )

        return jsonify({"reply": reply, "model": "Local Fallback Coach"})
    finally:
        conn.close()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
