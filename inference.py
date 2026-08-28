"""
inference.py
------------
Model loading + inference logic.

IMPORTANT: ColorDenoiseNet was trained exclusively on 32x32 CIFAR-10 crops.
Feeding it a full-resolution photo directly causes a scale mismatch - the
model's bottleneck was only ever trained to compress a 32x32 image, so on a
500x500 photo it "sees" a tiny fraction of the image per receptive field and
barely denoises anything (confirmed empirically: same model denoises a real
32x32 crop noticeably well, but does almost nothing on the full photo).

Fix: tile the image into 32x32 patches (matching training scale), denoise
each patch independently, and stitch them back together with overlapping,
blended edges to avoid visible seams between tiles.
"""

import os
import numpy as np
from tensorflow import keras

MODEL_PATH = os.environ.get("MODEL_PATH", "model/color_denoisenet_v2.keras")

# Must match the resolution the model was trained on (CIFAR-10 = 32x32).
TILE_SIZE = int(os.environ.get("TILE_SIZE", 32))
TILE_OVERLAP = int(os.environ.get("TILE_OVERLAP", 8))  # blended overlap between tiles

_model = None


def get_model():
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
    h, w = arr.shape[:2]
    new_h = int(np.ceil(h / multiple) * multiple)
    new_w = int(np.ceil(w / multiple) * multiple)
    pad_h, pad_w = new_h - h, new_w - w
    if pad_h == 0 and pad_w == 0:
        return arr, (h, w)
    padded = np.pad(arr, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
    return padded, (h, w)


def _blend_weight_map(tile_h, tile_w, overlap):
    """
    Ramps from 0 -> 1 -> 0 across the overlap region on each edge, 1 elsewhere.
    Used so overlapping tile predictions are averaged smoothly instead of
    producing a hard seam where two tiles meet.
    """
    wy = np.ones(tile_h, dtype=np.float32)
    wx = np.ones(tile_w, dtype=np.float32)
    if overlap > 0:
        ramp = np.linspace(0, 1, overlap, dtype=np.float32)
        wy[:overlap] = ramp
        wy[-overlap:] = ramp[::-1]
        wx[:overlap] = ramp
        wx[-overlap:] = ramp[::-1]
    return wy[:, None] * wx[None, :]


def denoise_array(rgb_uint8: np.ndarray, tile_size: int = None, overlap: int = None) -> np.ndarray:
    """
    rgb_uint8: HxWx3 uint8 RGB image, any size.
    Returns: HxWx3 uint8 RGB denoised image, same size as input.

    For images at or below the training tile size, this runs a single
    whole-image pass (identical to before). For larger images, it tiles
    with overlap + blending to match the scale the model was trained on.
    """
    tile_size = tile_size or TILE_SIZE
    overlap = overlap if overlap is not None else TILE_OVERLAP
    model = get_model()

    h, w = rgb_uint8.shape[:2]
    rgb_float = rgb_uint8.astype(np.float32) / 255.0

    # Small enough to match training scale directly - no tiling needed.
    if h <= tile_size and w <= tile_size:
        padded, (orig_h, orig_w) = pad_to_multiple(rgb_float, 8)
        pred = model.predict(padded[None, ...], verbose=0)[0]
        pred = np.clip(pred[:orig_h, :orig_w], 0.0, 1.0)
        return (pred * 255).astype(np.uint8)

    return _tiled_denoise(rgb_float, tile_size, overlap)


def _tiled_denoise(rgb_float: np.ndarray, tile_size: int, overlap: int) -> np.ndarray:
    model = get_model()
    h, w = rgb_float.shape[:2]
    stride = tile_size - overlap

    # pad so tiles cover the whole image exactly, using reflect padding at edges
    n_tiles_y = max(1, int(np.ceil((h - overlap) / stride)))
    n_tiles_x = max(1, int(np.ceil((w - overlap) / stride)))
    padded_h = n_tiles_y * stride + overlap
    padded_w = n_tiles_x * stride + overlap
    pad_h, pad_w = padded_h - h, padded_w - w
    padded = np.pad(rgb_float, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")

    accum = np.zeros((padded_h, padded_w, 3), dtype=np.float32)
    weight_accum = np.zeros((padded_h, padded_w, 1), dtype=np.float32)
    tile_weight = _blend_weight_map(tile_size, tile_size, overlap)[:, :, None]

    tiles, positions = [], []
    for ty in range(n_tiles_y):
        for tx in range(n_tiles_x):
            y0, x0 = ty * stride, tx * stride
            tile = padded[y0:y0 + tile_size, x0:x0 + tile_size]
            tiles.append(tile)
            positions.append((y0, x0))

    tiles = np.stack(tiles)  # already exactly tile_size (multiple of 8 assuming tile_size=32)
    preds = model.predict(tiles, batch_size=32, verbose=0)

    for pred, (y0, x0) in zip(preds, positions):
        accum[y0:y0 + tile_size, x0:x0 + tile_size] += pred * tile_weight
        weight_accum[y0:y0 + tile_size, x0:x0 + tile_size] += tile_weight

    stitched = accum / np.maximum(weight_accum, 1e-6)
    stitched = np.clip(stitched[:h, :w], 0.0, 1.0)
    return (stitched * 255).astype(np.uint8)


def denoise_batch(rgb_uint8_batch: np.ndarray) -> np.ndarray:
    """
    Batched version for VIDEO FRAMES that are already at/near training tile
    scale (e.g. if you pre-crop or downscale frames before calling this).
    For full-resolution video frames, prefer looping denoise_array (tiled)
    per frame instead - see main.py.
    """
    model = get_model()
    float_batch = rgb_uint8_batch.astype(np.float32) / 255.0
    preds = model.predict(float_batch, verbose=0)
    preds = np.clip(preds, 0.0, 1.0)
    return (preds * 255).astype(np.uint8)
