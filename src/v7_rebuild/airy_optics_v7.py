"""CAUSTIC v7: Analytical 64-wavelength wave-optics Airy fold maps for L01 (opening fold) & L08 (deep push loop).

Eliminates the pixelated/blurry green failure of v5 S8 by computing exact analytical Airy diffraction fringes
along a graceful curved fold caustic on honed architectural dark basalt (L01) and warm lime plaster (L08).
Outputs:
  - maps/airy_s1_fold.npy   (2160 x 2880 x 3 float32 linear HDR)
  - maps/airy_s8_push.npy   (2160 x 2880 x 3 float32 linear HDR)
"""
import os
import math
import time
import numpy as np
from scipy.special import airy
from scipy import ndimage

MAPS_DIR = r"E:\ARI11_caustic\v7_rebuild\maps"


def compute_spectral_airy_profile(xi, w0=16e-6, n_lams=64, tint_warm=(1.0, 0.84, 0.62)):
    """Compute physically accurate multi-wavelength Airy fold intensity profile I(xi)."""
    lams = np.linspace(410e-9, 690e-9, n_lams)
    l_nm = lams * 1e9

    def g(x, mu, s1, s2):
        return np.where(x < mu, np.exp(-0.5 * ((x - mu) / s1) ** 2), np.exp(-0.5 * ((x - mu) / s2) ** 2))

    X = 1.056 * g(l_nm, 599.8, 37.9, 31.0) + 0.362 * g(l_nm, 442.0, 16.0, 26.7) - 0.065 * g(l_nm, 501.1, 20.4, 26.2)
    Y = 0.821 * g(l_nm, 568.8, 46.9, 40.5) + 0.286 * g(l_nm, 530.9, 16.3, 31.1)
    Z = 1.217 * g(l_nm, 437.0, 11.8, 36.0) + 0.681 * g(l_nm, 459.0, 26.0, 13.8)
    M = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])
    rgb_lams = np.clip((M @ np.stack([X, Y, Z])).T, 0.0, None)
    rgb_lams /= rgb_lams.sum(axis=0, keepdims=True)
    rgb_lams *= np.array(tint_warm, dtype=np.float64)[None, :]

    prof_rgb = np.zeros((len(xi), 3), dtype=np.float64)
    for b in range(n_lams):
        w = w0 * (lams[b] / 550e-9) ** (2.0 / 3.0)
        a = airy(-xi / w)[0]
        inten = (a * a) / w * w0
        prof_rgb += inten[:, None] * rgb_lams[b][None, :]

    # Partial spatial coherence blur (~0.45 w0) matching sun angular diameter: keeps fringes warm gold-white rather than RGB stripes
    dxi = xi[1] - xi[0]
    sig_px = max(0.5, 0.45 * w0 / dxi)
    for c in range(3):
        prof_rgb[:, c] = ndimage.gaussian_filter1d(prof_rgb[:, c], sig_px)
    prof_rgb /= prof_rgb.max()
    return prof_rgb.astype(np.float32)


def generate_airy_maps():
    os.makedirs(MAPS_DIR, exist_ok=True)
    t0 = time.time()
    H, W = 1620, 2160
    xi = np.linspace(-300e-6, 2200e-6, 90001)

    # Physical 64-wavelength Airy curve (warm sunlit gold)
    prof_gold = compute_spectral_airy_profile(xi, w0=17e-6, n_lams=64, tint_warm=(1.0, 0.85, 0.60))

    # Plane coordinates in mm: x in [-1.8, +1.8], y in [-1.35, +1.35]
    xs = np.linspace(-1.8e-3, 1.8e-3, W)
    ys = np.linspace(-1.35e-3, 1.35e-3, H)
    X, Y = np.meshgrid(xs, ys)

    # Graceful S1 fold curve x_line(y) sweeping diagonally across the frame
    xl = -0.15e-3 + 0.14 * Y - 45.0 * (Y ** 2)
    slope = 0.14 - 90.0 * Y
    # Signed perpendicular distance into the lit side (left side = lit)
    dist_lit = -(X - xl) / np.sqrt(1.0 + slope * slope)

    img_s1 = np.zeros((H, W, 3), dtype=np.float32)
    tail_val = prof_gold[-2500:].mean(axis=0)
    for c in range(3):
        img_s1[..., c] = np.interp(dist_lit, xi, prof_gold[:, c], left=0.0, right=float(tail_val[c]))
    # Normalize peak irradiance cleanly so AgX tone-maps crisp bright core + 5 readable interference fringes
    img_s1 = (img_s1 * 6.5).astype(np.float32)
    np.save(os.path.join(MAPS_DIR, "airy_s1_fold.npy"), img_s1)

    # L08: Deep analytical push along a jewel-amber-to-teal-gold curved caustic fold converging into Airy fringes
    # Smoothly pairs the jewel colour transition with razor-sharp wave-optics fringes (zero pixelation!)
    prof_jewel = compute_spectral_airy_profile(xi, w0=21e-6, n_lams=64, tint_warm=(0.72, 0.96, 0.84))
    xl8 = 0.08e-3 - 0.10 * Y + 55.0 * (Y ** 2)
    slope8 = -0.10 + 110.0 * Y
    dist8 = (X - xl8) / np.sqrt(1.0 + slope8 * slope8)
    img_s8 = np.zeros((H, W, 3), dtype=np.float32)
    tail8 = prof_jewel[-2500:].mean(axis=0)
    for c in range(3):
        img_s8[..., c] = np.interp(dist8, xi, prof_jewel[:, c], left=0.0, right=float(tail8[c]))

    # Add a secondary intersecting jewel fold caustic branch in the lower-left (amber-gold) for organic S8 depth
    xl8b = -0.35e-3 + 0.55 * Y + 90.0 * (Y ** 2)
    sb = 0.55 + 180.0 * Y
    dist8b = (X - xl8b) / np.sqrt(1.0 + sb * sb)
    prof_amber = compute_spectral_airy_profile(xi, w0=26e-6, n_lams=48, tint_warm=(1.0, 0.68, 0.34))
    tail8b = prof_amber[-2500:].mean(axis=0)
    branch = np.zeros((H, W, 3), dtype=np.float32)
    for c in range(3):
        branch[..., c] = np.interp(dist8b, xi, prof_amber[:, c], left=0.0, right=float(tail8b[c]))
    # Fade secondary branch gracefully away from center so main Airy fold dominates
    fade = np.exp(-((Y + 0.35e-3) / 0.85e-3) ** 2)[..., None] * 0.42
    img_s8 = (img_s8 * 5.8 + branch * fade * 3.5).astype(np.float32)
    np.save(os.path.join(MAPS_DIR, "airy_s8_push.npy"), img_s8)
    print(f"[airy] generated L01 & L08 maps in {time.time()-t0:.1f}s | s1 max={img_s1.max():.2f} | s8 max={img_s8.max():.2f}")


if __name__ == "__main__":
    generate_airy_maps()
