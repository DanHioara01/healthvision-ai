# HealthVision AI — Documentatie proiect

Proiect cu sarcini axate pe inteligența artificială: un model **MobileNetV2** antrenat
pe **Food-101** (101 clase), evaluat și explicat cu **Grad-CAM**, integrat într-o
aplicație **Flask + SQLite + interfață web** care estimează valorile nutriționale și
urmărește consumul zilnic.

## Cuprins

1. [Structura proiectului (Sarcina 1)](#1-structura-proiectului-sarcina-1)
2. [Mediul de dezvoltare (Sarcina 2)](#2-mediul-de-dezvoltare-sarcina-2)
3. [Setul de date Food-101 (Sarcina 3)](#3-setul-de-date-food-101-sarcina-3)
4. [MobileNetV2 prin Transfer Learning (Sarcina 4)](#4-mobilenetv2-prin-transfer-learning-sarcina-4)
5. [Fine-tuning si experimente (Sarcina 5)](#5-fine-tuning-si-experimente-sarcina-5)
6. [Evaluarea modelului (Sarcina 6)](#6-evaluarea-modelului-sarcina-6)
7. [Grad-CAM si analiza erorilor (Sarcina 7)](#7-grad-cam-si-analiza-erorilor-sarcina-7)
8. [Flask si interfata (Sarcina 8)](#8-flask-si-interfata-sarcina-8)
9. [Sistemul nutritional si istoricul (Sarcina 9)](#9-sistemul-nutritional-si-istoricul-sarcina-9)
10. [Testare si finalizare (Sarcina 10)](#10-testare-si-finalizare-sarcina-10)
11. [Screenshoturi](#11-screenshoturi)
12. [Limite si stadiu real al rularii](#12-limite-si-stadiu-real-al-rularii)

---

## 1. Structura proiectului (Sarcina 1)

```
data/          Food-101 (descarcat de ml/data.py), splituri CSV, 30 fotografii de test
ml/            experimente ML: config, seed, data, models, train, evaluate,
               gradcam, error_analysis, own_photos_test, smoke_test
model/         class_names.json (101 clase), nutrition_101.json, greutati .keras
backend/       app.py (Flask), classifier.py (inferenta), groq_client.py, assets.py
frontend/      templates/index.html, static/css, static/js, static/images, samples
database/      db.py (schema SQLite + PostgreSQL), seed.py (101 alimente)
experiments/   rulari de antrenare, evaluare, analiza erorilor, testul pe 30 poze
notebooks/     HealthVision_AI_Colab.ipynb (antrenare pe GPU in Google Colab)
docs/          report.md, screenshots/
tests/         test_api.py (API, baza de date, calcule nutritionale)
experiments.md jurnalul fiecarui experiment de antrenare
app.py         lansator: python app.py
```

## 2. Mediul de dezvoltare (Sarcina 2)

| Componenta | Rol | Observatie |
| --- | --- | --- |
| Python 3.14 + `.venv` | Ruleaza aplicatia Flask, testele, clasificatorul local | `requirements.txt` |
| PyTorch + transformers | Inferenta locala cu model Food-101 (fallback) | instalate in `.venv` |
| TensorFlow + scikit-learn + matplotlib + Pillow | Antrenare, evaluare, Grad-CAM | `requirements-ml.txt`, in Google Colab GPU (Python 3.11) sau `.venv-tf` (Python 3.11) |
| Flask | Backend REST | `/predict`, `/api/scan`, `/api/journal` etc. |
| SQLite | Baza de date nutritionala + jurnal | `healthvision.db` |

Reproductibilitate: `ml/seed.py` (`set_seed`) fixeaza seed-ul **42** pentru Python,
NumPy si TensorFlow (`tf.keras.utils.set_random_seed`, `enable_op_determinism`).
Splitul train/val foloseste acelasi seed.

## 3. Setul de date Food-101 (Sarcina 3)

`ml/data.py`:

- **Descarcare**: arhiva oficiala `food-101.tar.gz` (5 GB: 101 clase x 1000 imagini).
- **Explorare**: `dataset_stats()` numara imaginile pe clasa; notebook-ul afiseaza
  distributia si 12 imagini din pipeline.
- **Impartire**: lista oficiala `meta/train.txt` (75.750 imagini) este impartita
  stratificat in **train 90% / validare 10%** (seed 42); `meta/test.txt` (25.250
  imagini, 250/clasa) ramane **test** si nu este folosit la antrenare.
  Rezultat: `data/splits/train.csv`, `val.csv`, `test.csv` (`relative_path,label`).
- **Pipeline `tf.data`**: citire JPEG -> resize **224x224** -> augmentare (doar train:
  RandomFlip, RandomRotation 0.12, RandomZoom 0.12, RandomContrast 0.10,
  RandomTranslation 0.08) -> `preprocess_input` MobileNetV2 ([-1, 1]) -> shuffle ->
  batch 32 -> prefetch. Validarea si testul nu sunt augmentate.

## 4. MobileNetV2 prin Transfer Learning (Sarcina 4)

`ml/models.py`:

- **E1 baseline** (`build_baseline_cnn`): CNN simplu de la zero, 4 blocuri
  Conv2D(32/64/128/256)-BatchNorm-MaxPool, GlobalAveragePooling, Dropout 0.3,
  Dense 256, Dense 101 softmax. LR 1e-3.
- **E2 MobileNetV2** (`build_transfer_model`): baza `MobileNetV2(include_top=False,
  weights="imagenet")` **inghetata**, GlobalAveragePooling, Dropout 0.2, Dense 256,
  Dropout 0.2, Dense 101 softmax. Se antreneaza doar capul nou, LR 1e-3.

Ambele folosesc Adam, CategoricalCrossentropy cu label smoothing 0.1 si metrici
`accuracy` (plus top-5 calculat la evaluare).

## 5. Fine-tuning si experimente (Sarcina 5)

- **E3** (`prepare_fine_tuning`): porneste din greutatile E2, dezgheata straturile
  MobileNetV2 de la indexul **100** pana la capat (BatchNormalization ramane
  inghetat) si recompileaza cu LR **1e-5**.
- Callbacks: `ModelCheckpoint` (dupa `val_accuracy`), `EarlyStopping` (patience 3,
  restore best), `ReduceLROnPlateau` (factor 0.3, patience 2, min_lr 1e-7).
- Fiecare rulare scrie in `experiments/runs/<ID>/` (`model.keras`, `history.json`,
  `training_log.csv`, `result.json`) si adauga un rand in tabelul din
  **`experiments.md`** (`ml/experiment_log.py`).

Tabelul comparativ (E1 / E2 / E3) este generat automat in `experiments.md` dupa
rulearea in Colab:

```bash
python -m ml.data --download --splits
python -m ml.train --experiment all
```

## 6. Evaluarea modelului (Sarcina 6)

`ml/evaluate.py` (pe splitul oficial de test):

- **top-1** si **top-5** accuracy;
- **precision, recall, F1** macro si weighted (scikit-learn), per clasa;
- **matricea de confuzie** 101x101 (`confusion_matrix.png`, `.csv`);
- clasele cele mai bune / cele mai slabe (`per_class_metrics.csv`),
  cele mai frecvente confuzii (`top_confusions.csv`), raport text;
- salvare `metrics.json`, `classification_report.txt`.

```bash
python -m ml.evaluate --model experiments/runs/E3_mobilenetv2_finetune/model.keras --split test
```

## 7. Grad-CAM si analiza erorilor (Sarcina 7)

- `ml/gradcam.py`: Grad-CAM pe ultimul strat convoluțional al MobileNetV2
  (`out_relu`): gradientul scorului clasei prezise fata de harta de activari,
  ponderi = media globala a gradientelor pe canale, `ReLU(sum(w * activari))`,
  normalizare [0, 1], suprapunere `jet` peste imagine. Salveaza original +
  harta + suprapunere.
- `ml/error_analysis.py`: ruleaza modelul pe test, colecteaza imaginile clasificate
  gresit (intai cele cu incredere mare) si scrie pentru **minimum 20** dintre ele:
  clasa reala, clasa prezisa, increderea, top-3, **suprapunerea Grad-CAM** si o
  **cauza sugerata** automata (aceeasi familie culinara, nume/ingredient comun,
  aspect similar, obiect parțial vizibil). Rezultate: `errors.csv`,
  `error_analysis.md`, `gradcam/*.png`, galerii 4x2 `gallery_*.png`.

## 8. Flask si interfata (Sarcina 8)

- `POST /predict` — endpoint-ul modelului: primeste `image` (multipart) sau
  `{"sample": "..."}`; intoarce **top 3 predictii** (clasa, nume, incredere),
  decizia fata de **pragul de incredere** (`accepted`, `threshold`, `warning`) si
  valorile nutritionale ale clasei de top din SQLite (per 100 g + portia estimata).
- `POST /api/scan` — folosit de interfața Scanner: aceeasi predictie + alimentul
  din baza de date + alternativele cu alimente.
- Pragul implicit este **60%** (`CONFIDENCE_THRESHOLD`); sub prag interfața afiseaza
  un avertisment roz si cere utilizatorului sa aleaga dintre cele 3 sugestii.
  Ex.: imaginea demo „Friptură" primeste Filet Mignon 43.5% (< 60%) → avertisment,
  iar top-3 arata Filet Mignon / Prime Rib / Steak.
- Interfața (mobile-first): Dashboard cu progres, apa, mese planificate, jurnal;
  Scanner cu fotografiere/incarcare, previzualizare, **top 3 cu bare de incredere**,
  slider de gramaj, selector de masa, salvare; Statistici; Chat AI; Profil.
  Limba: EN / RO.

Motorul de recunoaștere (`backend/classifier.py`) incearca in ordine:
1. `model/food101_mobilenetv2.keras` — modelul Keras antrenat de proiect (daca
   TensorFlow este instalat si fisierul exista);
2. `nateraw/vit-base-food101` — checkpoint public Food-101 (PyTorch/transformers),
   fallback local pentru laptopul de dezvoltare (fara TensorFlow), calibrat prin
   temperature scaling T = 0.25;
3. Groq Vision (daca `GROQ_API_KEY` exista) — doar daca nu exista model local;
4. ghicire offline dupa numele fisierului.

## 9. Sistemul nutritional si istoricul (Sarcina 9)

- Tabela `Alimente` este populata la pornire (`database/seed.py`) cu **101 clase
  Food-101** si valorile lor per 100 g (kcal, proteine, carbohidrati, grasimi,
  categorie, portie tipica) din `model/nutrition_101.json`. Seeder-ul este
  idempotent (nu dubleaza randurile).
- `POST /api/journal` calculeaza si salveaza: calorii = `kcal_100g * gramaj / 100`,
  la fel pentru macronutrienti; **pastreaza increderea modelului** (`incredere`) si
  motorul (`model_ai`) pentru fiecare inregistrare AI (intrarile manuale au `NULL`).
- Dashboard-ul si statisticile afiseaza increderea: in jurnal (`AI 99.4%`), in
  rezumatul zilnic (`Încredere medie model 99.7%`), grosier pe zile.
- Statistici zilnice si saptamanale/anuale, istoric cronologic pe zile si mese.

## 10. Testare si finalizare (Sarcina 10)

- **30 de fotografii reale** (`data/own_photos/`, 15 clase x 2 poze din splitul de
  validare Food-101, descarcate cu `data/fetch_test_photos.py`), rulate prin acelasi
  clasificator ca aplicatia (`python -m ml.own_photos_test`):

| Metric | Rezultat (model fallback local, fara TensorFlow) |
| --- | --- |
| Top-1 | 22 / 30 = **73.3%** |
| Top-5 | 30 / 30 = **100%** |
| Acceptate peste pragul de 60% | 27 / 30 (22 corecte din 27) |
| Erori prinse de prag (sub 60%) | 3: apple_pie_2 (33.5%), steak_1 (43.5%), steak_2 (36.0%) |

  Detalii: `experiments/own_photos/results.csv` si `summary.md`.
- **Verificarea calculelor**: `tests/test_api.py` verifica 101 alimente in baza,
  valorile per 100 g fata de JSON, calculul kcal/macrouri pentru 200 g, pastrarea
  increderii, media increderii pe zi, stergerea intrarilor (9 teste, toate trec).
- **Remedieri facute in timpul testarii**: eticheta `pelmeni` inlocuita cu
  `peking_duck` (lista oficiala Food-101), temperatura fallback-ului calibrata
  (raw, probabilitatile top-1 erau 5-30% si pragul nu era utilizabil), nume de
  clase afisate corect (ex. „<1%" pentru valori sub 1%).
- **Documentatie**: acest raport, `experiments.md`, `README.md`, notebook Colab.

## 11. Screenshoturi

Toate capturile sunt din aplicatia reala care ruleaza local (`http://127.0.0.1:5000`),
interfața in limba romana, dupa scanarea mostrelor demo.

### Dashboard cu progres zilnic, apa si mese

![Dashboard](screenshots/01_home_dashboard.png)

### Jurnalul zilei cu increderea modelului pentru fiecare inregistrare

![Jurnal cu incredere](screenshots/02_home_journal.png)

### Scanner: Pizza recunoscuta, top 3 predictii, prag 60%, valori nutritionale

![Scanner rezultat](screenshots/03_scanner_result.png)

### Scanner: incredere mica (43.5% < 60%) semnalata, top 3 afiseaza variantele apropiate

![Scanner incredere mica](screenshots/04_scanner_low_confidence.png)

### Statistici saptamanale + rezumat detaliat cu increderea medie a modelului

![Statistici](screenshots/05_statistics.png)

### Catalogul nutritional (101 clase Food-101) in fereastra de adaugare manuala

![Catalog 101 alimente](screenshots/06_food_catalog_101.png)

### Vedere de sus a dashboard-ului (progres, macrouri, apa)

![Dashboard sus](screenshots/01_home_dashboard.png)

## 12. Limite si stadiu real al rularii

- **Antrenarea completa pe Food-101 (E1/E2/E3) se ruleaza pe GPU in Google Colab**
  cu `notebooks/HealthVision_AI_Colab.ipynb` (arhiva are 5 GB; pe laptopul de
  dezvoltare nu exista GPU NVIDIA si TensorFlow nu suporta Python 3.14).
  Codul din `ml/` a fost verificat intr-un mediu Python 3.11 cu TensorFlow 2.22
  (`.venv-tf`): `python -m ml.smoke_test` (pipeline tf.data, E1/E2/E3 pe date
  sintetice, evaluare cu toate fisierele, Grad-CAM), `python -m ml.train
  --experiment E2_mobilenetv2_transfer --smoke` (antrenare 1 epoca + checkpoint
  + result.json) si `python -m ml.error_analysis` pe modelul de smoke. Aceste
  rulari verifica doar codul (date aleatorii, metrici fara sens). Tabelul din
  `experiments.md` se completeaza automat la rularea pe Food-101 in Colab.
- Pe laptopul de dezvoltare aplicatia foloseste **fallback-ul public**
  `nateraw/vit-base-food101` (ViT-B/16 antrenat pe Food-101), nu MobileNetV2.
  Cifrele din acest raport (73.3% top-1 pe 30 poze) sunt ale acestui fallback.
  Cand `model/food101_mobilenetv2.keras` exista, backend-ul il incarca prioritar.
- Pragul de 60% este calibrat pentru ieșirea softmax a modelului Keras; fallback-ul
  ViT foloseste temperature scaling T = 0.25 (`FOOD101_TEMPERATURE`).
- Valorile nutritionale sunt medii USDA aproximative per 100 g; portia estimata
  este orientativa si poate fi ajustata din slider inainte de salvare.
- Modelul poate confunda preparate similare (ex. fripturi intre ele, salate intre
  ele, cheesecake cu strawberry shortcake) — vezi `experiments/own_photos/summary.md`.
- Chat-ul AI foloseste Groq daca exista `GROQ_API_KEY`; altfel raspunde un coach
  local determinist bazat pe totalurile din SQLite.
