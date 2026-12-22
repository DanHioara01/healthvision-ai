"""
Groq API integration for HealthVision AI (Vision food scanning + Nutrition Chat).
Reads `GROQ_API_KEY` from environment variables or the project `.env` file.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import time
from typing import Any, Dict, List, Optional

import requests
from PIL import Image

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_VISION_MODEL = "qwen/qwen3.8-27b"
GROQ_CHAT_MODEL = "openai/gpt-oss-20b"
GROQ_CHAT_FALLBACK_MODEL = "qwen/qwen3.8-27b"

# Set when Groq answers 429 so a burst of scans does not keep hammering a rate
# limited model (each vision call costs a couple of thousand tokens).
_VISION_BLOCKED_UNTIL = 0.0


def get_groq_api_key() -> str:
    """Return GROQ_API_KEY from environment or local .env file."""
    env_key = os.environ.get("GROQ_API_KEY", "").strip()
    if env_key:
        return env_key

    env_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
    if os.path.isfile(env_path):
        with open(env_path, "r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if stripped.startswith("GROQ_API_KEY="):
                    return stripped.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def is_groq_configured() -> bool:
    return bool(get_groq_api_key())


def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Extract a JSON object from model output, stripping <think> or markdown fences."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        obj_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if obj_match:
            cleaned = obj_match.group(0)
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def _encode_image_base64(image_bytes: bytes, max_side: int = 640) -> str:
    """Resize if needed and encode image as JPEG base64 data URI."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def analyze_food_image(
    image_bytes: bytes,
    available_foods: Optional[List[str]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Use Groq Vision (`qwen/qwen3.8-27b`) to identify the food in `image_bytes`
    and return nutrition per 100g plus confidence and portion estimate.
    """
    global _VISION_BLOCKED_UNTIL

    api_key = get_groq_api_key()
    if not api_key:
        return None
    if time.time() < _VISION_BLOCKED_UNTIL:
        return None  # still rate limited from a recent call

    data_uri = _encode_image_base64(image_bytes)
    catalog_hint = ""
    if available_foods:
        # The full catalog keeps the name match correct; a truncated list made the
        # model pick whatever catalog item came first (a pizza became beef carpaccio).
        catalog_hint = (
            " If the food clearly matches one of these catalog items, use its exact name;"
            " otherwise use the usual English food name: "
            + ", ".join(available_foods)
            + "."
        )

    prompt = (
        "Identify the primary food or meal in this image."
        + catalog_hint
        + " Reply ONLY with valid JSON containing these exact keys: "
        '{"food_name": string, "confidence": number (0-100), '
        '"estimated_grams": number, "calories_100g": number, '
        '"carbs_100g": number, "proteins_100g": number, '
        '"fats_100g": number, "category": string, '
        '"alternatives": [{"food_name": string, "confidence": number}]}. '
        "Use standard USDA nutritional values per 100g."
    )

    payload = {
        "model": GROQ_VISION_MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_uri}},
                ],
            }
        ],
        "temperature": 0.1,
        "max_tokens": 500,
    }

    try:
        # Tapping several samples quickly fires concurrent scans, which used to hit
        # the rate limit and drop the whole request to the offline guesser.
        resp = None
        for attempt in range(2):
            try:
                resp = requests.post(
                    GROQ_CHAT_URL,
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                    timeout=25,
                )
            except requests.RequestException:
                resp = None
                if attempt == 0:
                    time.sleep(0.8)
                    continue
                return None

            if resp.status_code == 429:
                # A daily/quota limit is not fixed by retrying: pause vision calls
                # for a while instead of spending the next request on it too.
                _VISION_BLOCKED_UNTIL = time.time() + 60.0
                return None

            if resp.status_code >= 500:
                if attempt == 0:
                    time.sleep(0.8)
                    continue
                return None
            break

        if resp is None or resp.status_code != 200:
            return None

        content = resp.json()["choices"][0]["message"].get("content", "")
        parsed = _extract_json_object(content)
        if not parsed or not parsed.get("food_name"):
            return None

        food_name = str(parsed["food_name"]).strip()
        confidence = max(1.0, min(99.9, float(parsed.get("confidence", 92.0))))
        est_grams = max(10.0, min(1500.0, float(parsed.get("estimated_grams", 150.0))))

        alternatives = [{"food_name": food_name, "raw_label": food_name.lower().replace(" ", "_"), "confidence": round(confidence, 1)}]
        for alt in parsed.get("alternatives", [])[:2]:
            if isinstance(alt, dict) and alt.get("food_name"):
                alt_name = str(alt["food_name"]).strip()
                if alt_name.lower() != food_name.lower():
                    alternatives.append(
                        {
                            "food_name": alt_name,
                            "raw_label": alt_name.lower().replace(" ", "_"),
                            "confidence": round(float(alt.get("confidence", 70.0)), 1),
                        }
                    )

        return {
            "engine": f"Groq Vision · {GROQ_VISION_MODEL}",
            "predicted_food": food_name,
            "raw_label": food_name.lower().replace(" ", "_"),
            "confidence": round(confidence, 1),
            "estimated_grams": round(est_grams),
            "ai_nutrition": {
                "nume": food_name,
                "categorie": str(parsed.get("category") or "Food").strip(),
                "calorii_100g": round(max(0.0, float(parsed.get("calories_100g", 0))), 1),
                "carbohidrati_100g": round(max(0.0, float(parsed.get("carbs_100g", 0))), 1),
                "proteine_100g": round(max(0.0, float(parsed.get("proteins_100g", 0))), 1),
                "grasimi_100g": round(max(0.0, float(parsed.get("fats_100g", 0))), 1),
            },
            "alternatives": alternatives,
        }
    except Exception:
        return None


def chat_nutrition_coach(
    message: str,
    context: Dict[str, Any],
    history: Optional[List[Dict[str, str]]] = None,
) -> Optional[Dict[str, str]]:
    """Call Groq LLM (`openai/gpt-oss-20b`, fallback `qwen/qwen3.8-27b`) grounded in user SQLite data."""
    api_key = get_groq_api_key()
    if not api_key:
        return None

    user = context.get("user", {})
    summary = context.get("summary", {})
    entries = summary.get("entries", [])
    logged_list = ", ".join(
        f"{e['food_name']} ({e['grams']}g, {e['calories']} kcal, {e['meal']})" for e in entries[:12]
    ) or "No meals logged yet today."

    system_prompt = (
        "You are HealthVision AI, a helpful, concise personal nutritionist inside a mobile health app. "
        "Reply in the exact same language as the user's message (Romanian if they write in Romanian, English otherwise). "
        "Keep answers practical, clear, and concise (under 140 words unless asked for detail).\n\n"
        f"Live user profile & today's SQLite intake ({summary.get('date', 'today')}):\n"
        f"- Goal: {user.get('obiectiv', 'Balanced Nutrition')}\n"
        f"- Calories: {summary.get('calories', 0)} / {user.get('tinta_calorii', 2000)} kcal\n"
        f"- Carbs: {summary.get('carbs', 0)}g / {user.get('tinta_carbohidrati', 250)}g\n"
        f"- Proteins: {summary.get('proteins', 0)}g / {user.get('tinta_proteine', 140)}g\n"
        f"- Fats: {summary.get('fats', 0)}g / {user.get('tinta_grasimi', 65)}g\n"
        f"- Water: {summary.get('water_ml', 0)} / {user.get('tinta_apa_ml', 2000)} ml\n"
        f"- Meals logged today: {logged_list}"
    )

    messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
    for item in (history or [])[-6:]:
        role = item.get("role")
        text = (item.get("content") or "").strip()
        if role in ("user", "assistant") and text:
            messages.append({"role": role, "content": text})
    messages.append({"role": "user", "content": message})

    for model_name in (GROQ_CHAT_MODEL, GROQ_CHAT_FALLBACK_MODEL):
        try:
            resp = requests.post(
                GROQ_CHAT_URL,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model_name,
                    "messages": messages,
                    "temperature": 0.5,
                    "max_tokens": 1024,
                },
                timeout=25,
            )
            if resp.status_code != 200:
                continue
            msg = resp.json()["choices"][0]["message"]
            reply = re.sub(r"<think>.*?</think>", "", msg.get("content") or "", flags=re.DOTALL).strip()
            if reply:
                return {"reply": reply, "model": f"Groq · {model_name}"}
        except Exception:
            continue
    return None
