"""Tag TEXTURE candidates: where an undecoded cube probably is, from its black-and-white look alone.

ArUco needs ~2 px per code cell to DECODE a tag; this only needs to FIND it. Tags are achromatic AND full of strong
corners (code cells meet in two directions). Walls and ceilings are achromatic but smooth; clothes and furniture are
textured but weaker or coloured. Score = density of strong minimum-eigenvalue corners on low-saturation pixels over a
cube-sized box; the peak within a radius of the filter's prediction is the candidate (analysis/blob_experiment.py:
33 px median from the true cube where it decoded; closer than the coasting prediction in 64% of gap frames on a lab
session, 41% in a dim living room - hence a weak, gated, opt-in measurement: Tracker(texture=True)).
"""
import cv2
import numpy as np

MAX_SAT = 70            # HSV saturation (0-255) below which a pixel counts as black / white / grey
MIN_DENSITY = 0.06      # fraction of a cube-sized box that must be strong achromatic corners
PEAK_OVER_MEDIAN = 3.0  # ... and this many times the window's median density


def find_texture(bgr, uv, size_px, radius=None, max_half=300):
    """Candidate centre (px, this image) of a tag-textured cube near uv, or None. size_px: the cube's projected
    size; radius: how far from uv to accept (default max(1.5 size, 50 px))."""
    radius = max(1.5 * size_px, 50.0) if radius is None else radius
    half = int(min(max_half, radius + size_px))
    h, w = bgr.shape[:2]
    x0, y0 = int(uv[0]) - half, int(uv[1]) - half
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(w, x0 + 2 * half), min(h, y0 + 2 * half)
    if xb - xa < 12 or yb - ya < 12:
        return None
    crop = bgr[ya:yb, xa:xb]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    sat = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[:, :, 1]
    ev = cv2.cornerMinEigenVal(gray, blockSize=3, ksize=3)
    strong = (ev > max(0.02 * 255 ** 2 / 100, np.percentile(ev, 99) * 0.25)) & (sat < MAX_SAT)
    k = max(5, int(size_px) | 1)
    dens = cv2.boxFilter(strong.astype(np.float32), -1, (k, k))
    hi = float(dens.max())
    if hi < MIN_DENSITY or hi < PEAK_OVER_MEDIAN * max(float(np.median(dens)), 1e-3):
        return None
    yy, xx = np.unravel_index(int(np.argmax(dens)), dens.shape)
    c = np.array([xx + xa, yy + ya], float)
    return c if np.linalg.norm(c - np.asarray(uv, float)) <= radius else None
