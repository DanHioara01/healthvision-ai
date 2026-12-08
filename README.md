# HealthVision AI

Smart mobile-first food recognition and nutrition tracking web application built with **HTML5 / CSS3 / Vanilla JavaScript**, **Python Flask REST API**, **MobileNetV2**, and **SQLite**.

## Color Palette & Design System
- **Graphite (`#333232`)**: Primary text, headings, active icons, and contrast buttons
- **Muted Teal (`#9ABCA7`)**: Calorie & protein progress bars, active scanner accent, weekly chart bars, confirmation badges
- **Powder Blush (`#F7B2AD`)**: Carbs indicator, warm alerts, highlight elements
- **Almond Silk (`#CEB7B3`)**: Secondary backgrounds, fats indicator, subtle borders
- **Silver (`#B7B7B7`)**: Secondary labels, inactive nav icons, chart target guideline
- **Pure White (`#FFFFFF`) & Soft Gray (`#F8F9FA`)**: Minimalist layered card surfaces (`border-radius: 16px`)

## Project Structure
- `app.py` — Flask REST API (`/api/dashboard`, `/api/water`, `/api/foods`, `/api/scan`, `/api/journal`, `/api/statistics`, `/api/profile`, `/api/chat`)
- `database.py` — SQLite schema (`Utilizatori`, `Alimente`, `Jurnal_Zilnic`, `Consum_Apa`), initialized completely empty (0 rows)
- `groq_client.py` — Groq AI integration (`qwen/qwen3.8-27b` for Vision food scanning, `openai/gpt-oss-20b` for AI nutrition chat), configured via `.env` (`GROQ_API_KEY`)
- `ai_classifier.py` — Multi-tier food image classifier (Groq Vision primary, TensorFlow/PyTorch MobileNetV2 & offline visual fallback)
- `generate_assets.py` — Generates local circular meal images and demo food samples (`apple_sample.png`, `banana_sample.png`, `salad_sample.png`)
- `templates/index.html`, `static/css/style.css`, `static/js/app.js` — 5-tab mobile-first UI (`Home`, `Statistics`, `Scanner`, `AI Chat`, `Profile`)
- `tests/test_api.py` — End-to-end API & workflow tests

## Running Locally
```powershell
.\.venv\Scripts\python.exe app.py
```
Then open `http://127.0.0.1:5000` in your browser.
