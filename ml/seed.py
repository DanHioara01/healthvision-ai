"""Seed helper for reproducible runs (Sarcina 2)."""

from __future__ import annotations

import os
import random

from ml.config import SEED


def set_seed(seed: int = SEED) -> None:
    """Fix every random generator used by the training pipeline."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass
    try:
        import tensorflow as tf

        tf.keras.utils.set_random_seed(seed)
        try:
            tf.config.experimental.enable_op_determinism()
        except Exception:
            pass  # older TF versions: reproducibility seed is enough
    except Exception:
        pass  # TensorFlow not installed (for example in a test-only environment)
