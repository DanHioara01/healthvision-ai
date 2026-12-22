# HealthVision AI

Food recognition and nutrition tracking web app: a **MobileNetV2** image classifier
(101 Food-101 classes, Transfer Learning + fine-tuning) served by a **Flask** backend,
a mobile-first **HTML/CSS/JS** frontend and a **SQLite** nutrition database.

## Project structure (Sarcina 1)

```
data/          Food-101 dataset, split lists, 30 test photos + fetch script
ml/            ML experiments: config, seed, data pipeline, models, train,
               evaluate, gradcam, error_analysis, own_photos_test, smoke_test
model/         class_names.json, nutrition_101.json, trained weights (.keras)
backend/       Flask app (app.py), classifier (classifier.py), Groq client, assets
frontend/      templates/index.html, static/css, static/js, images, samples
database/      db.py (schema SQLite/PostgreSQL), seed.py (101 foods)
experiments/   training runs, evaluation outputs, error analysis, own photo test
notebooks/     HealthVision_AI_Colab.ipynb (GPU training on Google Colab)
docs/          report.md + screenshots/
tests/         API and nutrition calculation tests
experiments.md Log of every training run
app.py         Launcher (python app.py)
```

## Run the app

```powershell
.\.venv\Scripts\python.exe app.py
```

Open `http://127.0.0.1:5000`. On first start the app creates the SQLite tables and
seeds the 101 Food-101 classes with nutrition values (`database/seed.py`).

### How recognition works (Sarcina 8)

`POST /predict` and `POST /api/scan` accept a photo (`image` file field) or a demo
sample (`{"sample": "pizza_sample.jpg"}`). `backend/classifier.py` tries, in order:

1. `model/food101_mobilenetv2.keras` - the Keras MobileNetV2 trained by `ml/train.py`
   (needs TensorFlow). This is the project model.
2. `nateraw/vit-base-food101` - public Food-101 checkpoint (PyTorch/transformers),
   local demo fallback for machines without TensorFlow (temperature calibrated).
   Set `FOOD101_LOCAL_FALLBACK=off` on a 512 MB server to skip it and use Groq Vision.
3. Groq Vision (`GROQ_API_KEY` in `.env`) - only if no local model is loaded.
4. Offline guess from the filename.

Both endpoints return the **top 3 predictions** and a confidence decision:
`accepted = confidence >= threshold` (default 60%, env `CONFIDENCE_THRESHOLD`).
Below the threshold the UI shows a warning and asks the user to pick a suggestion.

### API

| Method | Path | Description |
| --- | --- | --- |
| POST | `/predict` | Model endpoint: top 3 + threshold + nutrition per 100 g |
| POST | `/api/scan` | App scan: prediction + SQLite food + alternatives |
| GET | `/api/health` | Engine, model, threshold status |
| GET | `/api/dashboard` | Daily summary, macros, water, entries with AI confidence |
| POST | `/api/water` | Add/set water intake |
| GET/POST | `/api/foods` | Search / add foods (101 seeded classes) |
| POST | `/api/journal` | Save a meal (`incredere`, `model_ai` kept per record) |
| DELETE | `/api/journal/<id>` | Remove an entry |
| GET | `/api/statistics` | Weekly / yearly charts, history with avg confidence |
| GET/PUT | `/api/profile` | Nutrition targets |
| POST | `/api/chat` | Nutrition coach (Groq, local fallback) |

## ML pipeline (Sarcina 2-7, 10)

```bash
python -m ml.data --download --splits      # Food-101 + train/val/test lists
python -m ml.train --experiment all        # E1 baseline, E2 transfer, E3 fine-tuning
python -m ml.evaluate --model experiments/runs/E3_mobilenetv2_finetune/model.keras
python -m ml.gradcam --model model/food101_mobilenetv2.keras --image photo.jpg --out gradcam.png
python -m ml.error_analysis --model experiments/runs/E3_mobilenetv2_finetune/model.keras --split test
python -m ml.own_photos_test               # 30 real photos through the app classifier
```

TensorFlow does not support Python 3.14; use Google Colab GPU and
`notebooks/HealthVision_AI_Colab.ipynb` (or Python 3.11/3.12 with `requirements-ml.txt`).
For Colab, upload `HealthVision_AI_Colab.zip` (packed `ml/`, `model/*.json`,
`requirements-ml.txt`); the first notebook cell unzips it automatically.
`python -m ml.smoke_test` checks the ML code with synthetic data (no download).

## Tests

```powershell
$env:HV_NO_WARMUP = "1"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Design system

Graphite `#333232`, Muted Teal `#9ABCA7`, Powder Blush `#F7B2AD`, Almond Silk `#CEB7B3`,
Silver `#B7B7B7`, Pure White `#FFFFFF`, Soft Gray `#F8F9FA`; cards with 16px radius.

See `docs/report.md` for the full documentation and `docs/screenshots/` for screenshots.
