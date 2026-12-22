# model/ — AI model artifacts

| File | Role |
| --- | --- |
| `class_names.json` | The 101 Food-101 classes in model output order (index = class id). |
| `nutrition_101.json` | Nutrition values per 100 g and the typical portion (g) for each of the 101 classes. Seeded into SQLite `Alimente`. |
| `food101_mobilenetv2.keras` | **The model trained by this project** (MobileNetV2 + 101-class head, fine-tuned with `ml/train.py`). Put the file here after training in Colab. The Flask backend loads it first (`backend/classifier.py`). |

## Getting the trained weights

```bash
# In Google Colab (GPU) or a machine with TensorFlow:
python -m ml.train --experiment all
cp experiments/runs/E3_mobilenetv2_finetune/model.keras model/food101_mobilenetv2.keras
```

When `model/food101_mobilenetv2.keras` is missing or TensorFlow is not
installed, the backend uses the public Hugging Face checkpoint
`nateraw/vit-base-food101` (ViT-B/16 fine-tuned on Food-101, temperature
calibrated) as a local demo fallback. Set `FOOD101_HF_MODEL_ID` to change it,
or `FOOD101_MODEL_PATH` to load another Keras model path.
