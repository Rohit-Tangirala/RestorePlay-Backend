"""
inference.py
------------
Model loading + the actual noisy->denoised inference logic.
Kept separate from main.py so it's easy to unit-test in isolation.
"""

import os
import numpy as np
from tensorflow import keras

MODEL_PATH = os.environ.get("MODEL_PATH", "model/color_denoisenet_v2.keras")

_model = None  # loaded once, lazily, on first use


def get_model():
    """Load the model once and cache it. Raises a clear error if missing."""
    global _model
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Model file not found at '{MODEL_PATH}'. Train it in Colab "
                f"(train_colordenoisenet_v2.py) and place the .keras file there."
            )
        _model = keras.models.load_model(MODEL_PATH, compile=False)
    return _model


def pad_to_multiple(arr, multiple=8):
    """Pad an HxWx3 float array so H and W are both divisible by `multiple`.
    Needed because the model downsamples 3 times (/8) internally."""
    h, w = arr.shape[:2]
    new_h = int(np.ceil(h / multiple) * multiple)
    new_w = int(np.ceil(w / multiple) * multiple)
    pad_h, pad_w = new_h - h, new_w - w
    if pad_h == 0 and pad_w == 0:
        return arr, (h, w)
    padded = np.pad(arr, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
    return padded, (h, w)


def denoise_array(rgb_uint8: np.ndarray) -> np.ndarray:
    """
    rgb_uint8: HxWx3 uint8 RGB image (already however-noisy it is).
    Returns: HxWx3 uint8 RGB denoised image, same size as input.
    """
    model = get_model()
    rgb_float = rgb_uint8.astype(np.float32) / 255.0
    padded, (orig_h, orig_w) = pad_to_multiple(rgb_float, 8)

    pred = model.predict(padded[None, ...], verbose=0)[0]
    pred = pred[:orig_h, :orig_w]
    pred = np.clip(pred, 0.0, 1.0)
    return (pred * 255).astype(np.uint8)


def denoise_batch(rgb_uint8_batch: np.ndarray) -> np.ndarray:
    """
    Batched version for video frames - much faster than calling denoise_array
    in a Python loop, since it's one model.predict() call for the whole batch.
    All frames in the batch MUST already be the same padded size.
    """
    model = get_model()
    float_batch = rgb_uint8_batch.astype(np.float32) / 255.0
    preds = model.predict(float_batch, verbose=0)
    preds = np.clip(preds, 0.0, 1.0)
    return (preds * 255).astype(np.uint8)
