# Experiments - HealthVision AI

Every training run (Sarcina 4-5) is appended here automatically by `ml/train.py`
(`ml/experiment_log.py` writes the table below from `experiments/log.jsonl`).

<!-- EXPERIMENTS:START -->
| ID | Data | Model | Strategie | Epoci | LR | Augmentare | Val top-1 (%) | Val top-5 (%) | Timp (s) | Observatii |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E1_baseline_cnn | - | CNN simplu (4 blocuri Conv-BN-MaxPool) | Antrenat de la zero | 25 | 0.001 | Da | - | - | - | Se completeaza dupa rularea in Colab |
| E2_mobilenetv2_transfer | - | MobileNetV2 (ImageNet) + cap nou 101 clase | Transfer Learning (baza inghetata) | 12 | 0.001 | Da | - | - | - | Se completeaza dupa rularea in Colab |
| E3_mobilenetv2_finetune | - | MobileNetV2 + cap 101 clase | Fine-tuning de la stratul 100 | 12 | 0.00001 | Da | - | - | - | Se completeaza dupa rularea in Colab |
<!-- EXPERIMENTS:END -->

## Cum se ruleaza

```bash
# In Google Colab (GPU): notebooks/HealthVision_AI_Colab.ipynb, sau local cu TensorFlow:
python -m ml.data --download --splits
python -m ml.train --experiment E1_baseline_cnn
python -m ml.train --experiment E2_mobilenetv2_transfer
python -m ml.train --experiment E3_mobilenetv2_finetune
```

Fiecare rulare salveaza in `experiments/runs/<ID>/`: `model.keras` (cel mai bun
dupa `val_accuracy`), `history.json`, `training_log.csv` si `result.json`.

## Setari comune

| Parametru | Valoare |
| --- | --- |
| Seed | 42 (`ml/seed.py`) |
| Imagine | 224 x 224, `preprocess_input` MobileNetV2 ([-1, 1]) |
| Batch | 32 |
| Split | Food-101 oficial: train 75,750 -> train 90% / val 10% (stratificat); test 25,250 |
| Augmentare (doar train) | RandomFlip, RandomRotation(0.12), RandomZoom(0.12), RandomContrast(0.10), RandomTranslation(0.08) |
| Loss | CategoricalCrossentropy cu label smoothing 0.1 |
| Callbacks | ModelCheckpoint (val_accuracy), EarlyStopping (patience 3, restore best), ReduceLROnPlateau (factor 0.3, patience 2, min_lr 1e-7) |

## Descrierea experimentelor

- **E1_baseline_cnn** - CNN cu 4 blocuri Conv2D-BatchNorm-MaxPool (32/64/128/256 filtre),
  GlobalAveragePooling, Dropout 0.3, Dense 256, Dense 101 softmax. Antrenat de la zero,
  LR 1e-3. Rol: baseline pentru a arata castigul adus de Transfer Learning.
- **E2_mobilenetv2_transfer** - MobileNetV2 pre-antrenat pe ImageNet cu baza inghetata
  (`trainable=False`, `training=False`), GlobalAveragePooling, Dropout 0.2, Dense 256,
  Dropout 0.2, Dense 101 softmax. Se antreneaza doar capul nou (~292k parametri
  antrenabili), LR 1e-3.
- **E3_mobilenetv2_finetune** - porneste din greutatile E2, dezgheata straturile
  MobileNetV2 de la indexul 100 pana la capat (BatchNormalization ramane inghetat),
  recompileaza cu LR 1e-5 si continua antrenarea cu EarlyStopping + ReduceLROnPlateau.

## Rezultate pe 30 de fotografii reale (Sarcina 10, rulate local)

Rularea de fata a fost facuta pe calculatorul local (fara GPU NVIDIA, fara TensorFlow:
Python 3.14). Backend-ul foloseste atunci modelul fallback din Hugging Face
(`nateraw/vit-base-food101`, ViT-B/16 antrenat pe Food-101, calibrare prin temperature
scaling T = 0.25). Modelul propriu Keras MobileNetV2 (`model/food101_mobilenetv2.keras`)
este incarcat prioritar dupa antrenarea in Colab.

| Metric | Valoare |
| --- | --- |
| Imagini | 30 (15 clase x 2) |
| Top-1 | 22 / 30 = 73.3% |
| Top-5 | 30 / 30 = 100% |
| Acceptate peste pragul de 60% | 27 / 30 (22 corecte din 27) |
| Erori sub prag (flagate) | 3 (apple_pie_2, steak_1, steak_2) |

Detalii: `experiments/own_photos/summary.md` si `experiments/own_photos/results.csv`.
