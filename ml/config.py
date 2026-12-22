"""
Shared configuration for the HealthVision AI ML experiments (Sarcina 1-7).

All paths are relative to the project root so the same code runs locally and
in Google Colab.
"""

from __future__ import annotations

import os

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------------------------------------------------------------- reproducibility
SEED = 42

# ---------------------------------------------------------------- dataset
IMG_SIZE = 224
IMG_SHAPE = (IMG_SIZE, IMG_SIZE, 3)
NUM_CLASSES = 101
BATCH_SIZE = 32
VALIDATION_FRACTION = 0.10  # 10% of the official train split becomes validation
AUTOTUNE = -1  # tf.data.AUTOTUNE

DATA_DIR = os.path.join(ROOT_DIR, "data")
RAW_DIR = os.path.join(DATA_DIR, "food-101")
SPLITS_DIR = os.path.join(DATA_DIR, "splits")
OWN_PHOTOS_DIR = os.path.join(DATA_DIR, "own_photos")
MODEL_DIR = os.path.join(ROOT_DIR, "model")
EXPERIMENTS_DIR = os.path.join(ROOT_DIR, "experiments")
CLASS_NAMES_PATH = os.path.join(MODEL_DIR, "class_names.json")
NUTRITION_PATH = os.path.join(MODEL_DIR, "nutrition_101.json")

# ---------------------------------------------------------------- training
EPOCHS_HEAD = 12        # E2: train only the new classification head
EPOCHS_BASELINE = 25    # E1: small CNN trained from scratch
EPOCHS_FINETUNE = 12    # E3: fine-tuning the top of MobileNetV2
LR_BASELINE = 1e-3
LR_HEAD = 1e-3
LR_FINETUNE = 1e-5
DROPOUT = 0.2
LABEL_SMOOTHING = 0.1
FINE_TUNE_AT = 100      # unfreeze MobileNetV2 layers from this index upward (base has 154)
EARLY_STOPPING_PATIENCE = 3
REDUCE_LR_PATIENCE = 2
REDUCE_LR_FACTOR = 0.3
MIN_LR = 1e-7

# ---------------------------------------------------------------- inference
LAST_CONV_LAYER = "out_relu"  # last ReLU in MobileNetV2 -> Grad-CAM target layer
CONFIDENCE_THRESHOLD = 0.60   # top-1 below 60% is flagged as low confidence

# ---------------------------------------------------------------- experiments
EXPERIMENTS_MD = os.path.join(ROOT_DIR, "experiments.md")
