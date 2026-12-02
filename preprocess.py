"""Turns a hand-drawn image (any size) into the 8x8 format the CNN was trained on."""
import numpy as np
from PIL import Image

def to_8x8(img: Image.Image, invert: bool = False) -> np.ndarray | None:
    """Return an 8x8 float array (0-16, ink = high) or None if the image is blank."""
    g = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
    if invert:                                   # dark ink on light paper (uploads)
        g = 1.0 - g
    elif g.mean() > 0.5:                         # auto-detect light backgrounds
        g = 1.0 - g
    g = np.clip((g - g.min()) / max(g.max() - g.min(), 1e-6), 0, 1)
    ys, xs = np.where(g > 0.25)
    if len(ys) < 12:
        return None
    g = g[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = g.shape
    s = 8.0 / max(h, w)
    nh, nw = min(8, max(1, round(h * s))), min(8, max(1, round(w * s)))
    small = np.asarray(Image.fromarray((g * 255).astype("uint8")).resize((nw, nh), Image.BOX), np.float32) / 255
    canvas = np.zeros((8, 8), np.float32)
    canvas[(8 - nh) // 2:(8 - nh) // 2 + nh, (8 - nw) // 2:(8 - nw) // 2 + nw] = small
    m = canvas.sum()                              # centre by centre-of-mass
    cy, cx = (np.indices(canvas.shape) * canvas).reshape(2, -1).sum(1) / m
    canvas = np.roll(canvas, (round(3.5 - cy), round(3.5 - cx)), axis=(0, 1))
    return canvas / canvas.max() * 16.0
