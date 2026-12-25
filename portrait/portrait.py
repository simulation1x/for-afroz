"""Convert a photo into a colored-pencil sketch portrait while keeping its colors.

Usage: python portrait.py input.jpg output.jpg
"""
import sys

import cv2
import numpy as np


def pencil_strokes(shape, angle_deg, seed, length=21):
    """Generate a directional hatching texture (values ~0..1)."""
    rng = np.random.default_rng(seed)
    noise = rng.random(shape[:2]).astype(np.float32)
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1.0
    m = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), angle_deg, 1.0)
    k = cv2.warpAffine(k, m, (length, length))
    k /= k.sum()
    tex = cv2.filter2D(noise, -1, k)
    tex = cv2.normalize(tex, None, 0, 1, cv2.NORM_MINMAX)
    return tex


def color_pencil(img):
    h, w = img.shape[:2]
    f = img.astype(np.float32) / 255.0

    # 1. Pencil outline: classic "dodge" sketch on luminance
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    inv_blur = cv2.GaussianBlur(255 - gray, (0, 0), sigmaX=max(w, h) / 300)
    dodge = cv2.divide(gray, 255 - inv_blur, scale=256)
    sketch = np.clip(dodge.astype(np.float32) / 255.0, 0, 1)
    sketch = sketch ** 2.2  # darken graphite lines

    # 2. Soft colour layer (smoothed, like pigment laid with pencil)
    smooth = cv2.bilateralFilter(img, 9, 60, 60)
    smooth = cv2.bilateralFilter(smooth, 9, 60, 60)
    col = smooth.astype(np.float32) / 255.0
    hsv = cv2.cvtColor(smooth, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * 1.15, 0, 255)
    col = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32) / 255.0

    # 3. Cross-hatching texture modulating the colour (paper shows through)
    t1 = pencil_strokes(img.shape, 45, 1)
    t2 = pencil_strokes(img.shape, -45, 2)
    lum = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    # Darker regions get denser strokes
    hatch = 0.55 * t1 + 0.45 * np.where(lum[..., None].squeeze() < 0.55, t2, 1.0)
    hatch = 0.55 + 0.45 * hatch
    paper = np.array([0.97, 0.98, 1.0], np.float32)  # warm white paper (BGR)
    strength = 0.80
    colored = paper * (1 - strength) + col * strength
    colored = 1 - (1 - colored) * hatch[..., None]

    # 4. Combine colour with graphite lines (multiply)
    out = colored * (0.15 + 0.85 * sketch[..., None])

    # 5. Paper grain
    rng = np.random.default_rng(7)
    grain = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 0.8)
    out = out * (1 + 0.025 * grain[..., None])
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    image = cv2.imread(src)
    if image is None:
        sys.exit(f"Cannot read {src}")
    cv2.imwrite(dst, color_pencil(image), [cv2.IMWRITE_JPEG_QUALITY, 95])
    print("Saved", dst)
