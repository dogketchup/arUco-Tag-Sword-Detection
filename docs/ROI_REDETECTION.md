# ROI re-detection: finding far-away tags by zooming into where the sword should be

*A step-by-step explanation of the idea, the math and the code. Code: `Tracker._roi_redetect` and
`Tracker._predicted_cubes` in `shinai/tracker.py`. Switch: `--roi`, `ROI=1`, or the web UI checkbox. Tests:
`tests/test_roi.py`.*

---

## 1. The problem: far tags are just too small

A camera is (almost) a pinhole. Something of size `S` at distance `Z` appears `f·S/Z` pixels big, where `f` is the
focal length in pixels: about 1070 px for the current stereo camera, about 887 px for the iPhone in landscape.

Our tags are 35 mm. With the stereo camera:

| distance | tag size | pixels per code cell (tag = 7 × 7 cells) |
|---|---|---|
| 1 m | 37 px | 5.4 |
| 2 m | 19 px | 2.7 |
| 3 m | 12.5 px | 1.8 |
| 4 m | 9.4 px | 1.3 |

A `DICT_ARUCO_ORIGINAL` tag is a 5 × 5 grid of black and white **bits** inside a 1-cell black border, so 7 cells across.
To read a bit you need that cell to cover at least a couple of pixels. In the live sessions, where fencers stand
2–4 m from the camera, the tags sit right at that edge. That's why the benchmark showed the far swords **detected**
in only 13–39% of frames.

## 2. How the ArUco detector reads a tag, and where small tags fall out

OpenCV's detector (`cv2.aruco.ArucoDetector`) does roughly this on the **whole image**:

1. **Adaptive threshold.** Each pixel is compared with the average of a window around it, at several window sizes
   (3 to 23 px), giving black-and-white images.
2. **Find contours.** These are outlines of the black blobs.
3. **Keep the squares.** Each outline is approximated with a polygon. Keep it only if it has 4 corners, is convex,
   and has a perimeter of at least `minMarkerPerimeterRate` × the image size. The default is 3% of 1600 px = 48 px,
   so a tag must be **at least ~12 px wide** to survive.
4. **Read the bits.** Undo the perspective so the square becomes a flat 7 × 7 grid, threshold each cell (Otsu),
   check the border, and look the 5 × 5 bits up in the dictionary.
5. **Refine the corners** to sub-pixel accuracy (`CORNER_REFINE_SUBPIX`).

A 12 px tag fails in several of these steps at once. It's at the size cut-off in step 3. Its polygon has only a
handful of pixels to fit 4 corners to. And in step 4 each cell is under 2 px wide, so cells blend into each other.

## 3. The idea: look where the sword should be, and zoom in

We usually **know roughly where the cube is**. The Kalman filter predicted it, and a frame ago we saw it. So:

1. **Where:** project the predicted cube centre into the image.
2. **How big a window:** the cube itself plus the prediction's uncertainty.
3. **Crop** that window out of the image.
4. **Upscale** the crop so the cube spans ~160 px.
5. **Run the same detector** on the crop. The tags are now large enough for steps 1–5 above.
6. **Map the found corners back** to full-image pixels and add them to the frame's detections. Only tags that
   belong to that cube and weren't already found are added.

The pose estimation downstream doesn't know or care that a tag came from a crop.

### 3.1 Where: projecting the prediction

The filter gives the cube centre in the world. Moving it into camera coordinates is a rigid transform,
`X_cam = R·X_world + t` (the inverse of the camera's world pose). For the second stereo eye, also apply the
stereo extrinsics `X_eye2 = T21·X_cam1`. The pixel is then the pinhole projection plus lens distortion:

```
u = f_x · x_d + c_x,   v = f_y · y_d + c_y,      (x_d, y_d) = distort(X/Z, Y/Z)
```

`cv2.projectPoints` does this, including the distortion. Which prediction is used:
- **rigid filter:** its predicted pose at this frame's time (both ends);
- **point filters:** each point's prediction;
- **Kalman off:** the last measured pose.

### 3.2 How big: the focus region

The window must contain the cube even if the prediction is a bit off. Two parts:

- **The cube itself:** about `f · 0.088 m / Z` px. The cube is 88 mm.
- **The prediction's uncertainty:** the filter knows how unsure it is. A 1-sigma position uncertainty `σ` (m)
  projects to about `σ_px = f · σ / Z` pixels. To contain the true position about 99.7% of the time, cover 3σ. The
  full version, an ellipse rather than a circle, is in 3.2b.

```
half-width (x and y separately) = clamp( max(0.8 · cube_px + 3 · σ_px,  1.6 · cube_px,  40 px),  ≤ 400 px )
```

A confident filter gives a tight window (fast, few distractions). A filter that's been coasting gives a wide one.
The 400 px cap keeps the cost bounded and avoids picking up other tags.

### 3.2b The prediction drives everything: an ellipse, a depth range, a pixel budget

The Kalman filter's **predict step** doesn't only say *where* the cube should be. Its covariance says **how unsure**
it is, and in which directions. The search uses all of that (`Tracker._predicted_cubes`, `_image_covariance`):

**1. The uncertainty in the image is an ellipse.** The 3-D position covariance `C` (3 × 3) is pushed through the
camera's projection. For a small change in the 3-D point, the pixel changes by `J · ΔX`, where `J` is the
projection's Jacobian:

```
J = | f/Z   0    −f·X/Z² |          Σ_img = J · C · Jᵀ           (2 × 2, pixels²)
    |  0   f/Z   −f·Y/Z² |
```

The eigenvectors of `Σ_img` are the ellipse's axes, and the square roots of the eigenvalues are its 1-σ radii. The
search window is the box around the **3σ ellipse** plus the cube: long in the direction the filter is unsure about
(often along the motion), tight across it. The demo videos draw this ellipse in light blue. For the rigid filter, the
tip cube's covariance includes the lever arm: `C_tip = J_t P J_tᵀ` with `J_t = [I, −[R t_tip]×, 0, 0]`, so an
orientation doubt becomes a position doubt at the tip, 0.8 m away.

**2. Zoom for the far end of the depth range.** The distance along the line of sight is the most uncertain part,
especially for a single camera: `σ_Z = √(ℓᵀ C ℓ)`, with ℓ the viewing direction. If the cube is further away than
predicted it's smaller, so the zoom is chosen for `Z + 2σ_Z`:
```
zoom = min(4, 160 px / (f · cube / (Z + 2σ_Z)))
```
An uncertain depth gets **more** zoom, not less.

**3. A pixel budget.** Detection cost grows with the number of pixels. A big window times a big zoom gets expensive
fast: 800 px × 4 = a 3200 px crop. So the zoomed crop is capped at `ROI_BUDGET_PX` = 1100 × 1100:
```
zoom = min(zoom, √(budget / window area))
```
A confident prediction (small window) gets the full zoom. An unsure one (big window) gets less, and the cost stays
bounded. Measured on session 170748 (733 frames, one thread):

| ROI | sword_1 measured | sword_2 measured | fps |
|---|---|---|---|
| off | 340 | 280 | 16.4 |
| budget 800² | 345 | 280 | 15.9 |
| **budget 1100²** (default) | 359 | **318** | 13.6 |
| no budget | **375** | 304 | 10.2 |

### 3.3 Zoom: upscaling with bicubic interpolation

```
scale s = min(4, 160 px / cube_px at Z + 2σ_Z, √(budget / area))     (skipped if the cube is already big)
crop' = cv2.resize(crop, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
```

**Bicubic interpolation** estimates each new pixel from the 4 × 4 nearest original pixels with a smooth cubic curve.
It does **not** invent detail: a cell that was blurred into its neighbours stays blurred. What it does is let the
detector's fixed-size steps work at the right scale:
- the 12 px size cut-off becomes ~48 px;
- the threshold windows (3–23 px) now span parts of one cell instead of the whole tag;
- the 4-corner polygon has enough points to fit;
- each cell is sampled with several pixels.

**The information limit.** Sampling theory says you need about 2 pixels per smallest detail to keep it. Below
~2 px per cell (~3 m for us) the bits are mixed together in the original pixels, and no upscaling can separate them.
The synthetic test hits exactly this wall: tracking reaches **3.0 m** with ROI against **1.6 m** without, and
stops there.

### 3.4 Mapping the corners back (the half-pixel detail)

The detector returns corners in **crop'** pixels. To go back you undo the scale and add the crop's offset
`(x₀, y₀)`, but carefully. OpenCV's `resize` aligns **pixel centres**, not pixel edges: the centre of original
pixel `x` is at `x + 0.5` in edge coordinates, and it lands on `s·(x + 0.5)` in the upscaled image. So:

```
x' + 0.5 = s · (x + 0.5)     =>     x = (x' + 0.5) / s − 0.5 + x₀
```

The naive `x = x'/s + x₀` is off by `0.5 − 0.5/s`, which is **0.375 px at 4×**. That's a systematic shift of every
corner in the same direction, which biases the pose. Measured on a synthetic tag: centre-aligned mapping agrees with
the full-image corners to 0.07–0.25 px, the naive one only to 0.29–0.38 px.

A bonus: corner refinement ran on the **upscaled** crop, so the corners were refined on a finer grid.

### 3.5 Why not simply upscale the whole image?

Cost: 4× upscaling means 16× the pixels, so detection takes ~16× as long, on every frame. It would also find more
false squares in the background. A crop around a 20 px cube with its 3σ margin is about 100 × 100 px, which becomes
400 × 400 px after upscaling. That's a tiny fraction of a 1600 × 1200 frame.

## 4. When does it run? (every frame, but only where it can help)

For **every frame**, for **each cube** (base, tip) of **each sword**, in **each eye**, it runs if:
- that cube was **not** decoded by the normal full-image detection in that eye (otherwise there's nothing to add);
- there is a **recent** measurement of that sword, within the last 0.5 s (`ROI_MAX_AGE`), so the prediction is
  trustworthy;
- the cube would appear **small** (upscale factor ≥ 1.5, i.e. smaller than ~107 px).

A cube that ROI re-detection finds becomes a normal measurement. That refreshes the track, which keeps the
prediction fresh, which aims the next frame's window. So once the sword is being tracked, it **keeps itself going**
frame after frame while the sword moves away. If the chain breaks (the sword leaves the view, is hidden for more than
0.5 s, or goes beyond ~3 m), ROI stops, and the full-image detector has to find the sword again first.

Possible next step: a slow, periodic wider search around the last known position to re-acquire a far sword after a
break.

## 5. Results

**Synthetic** (`tests/test_roi.py`, stereo, sword walking away at 1 m/s from 1 m to 4.2 m):

```
ROI off:  SSSSSSSSSSSSSSSSMM............................................        (last measured at 1.57 m)
ROI on :  SSSSSSSSSSSSSSSSMMMMMMMMMMMMMMMMMMMMMMMMM.MMMMMMMM..MMM..M...M....    (last measured at 3.03 m)
          S = stereo pose, M = mono pose, . = no cube found
```

Frames between 1.7 and 3 m with a cube measurement: **0 / 40 without, 32 / 40 with**.

### Real footage: the benchmark at commit `d40378c` (`benchmarks/BENCHMARK_d40378cbc3.md`)

All 18 recordings, 900 frames each, ROI off vs on. Coverage % / tip jitter p90 (mm) for the **far** swords in the
live stereo sessions:

| session, sword | detected % (ROI off) | rigid+adapt: off → on | rigid+lines: off → on |
|---|---|---|---|
| 165235 sword_1 | 46 | 50 / 97 → **53** / 100 | 54 / 164 → **56 / 131** |
| 170748 sword_1 | 51 | 53 / 153 → **56 / 146** | 59 / 270 → **60 / 189** |
| 170748 sword_2 | 42 | 47 / 131 → **49** / 143 | 52 / 180 → **53 / 162** |
| 171339 sword_1 | 89 | 91 / 172 → **96 / 165** | 94 / 215 → **95 / 178** |
| 171339 sword_2 | 18 | 22 / 96 → **25** / 120 | 26 / 337 → 26 / **170** |

Over all 17–18 video × sword pairs (medians):

| config | coverage | jitter med / p90 (mm) | jumps per 100 | fps (1 thread) |
|---|---|---|---|---|
| rigid+adapt | 72.6% | 11.8 / 49.9 | 0.56 | 5.2 |
| **rigid+adapt+roi** | 72.4% | **9.6 / 49.0** | 0.54 | 3.7 |
| rigid+lines | 74.8% | 15.1 / 62.4 | 0.61 | 3.6 |
| **rigid+lines+roi** | 74.7% | **11.9 / 54.8** | **0.36** | 2.9 |

What this says:
- **Far swords: +1 to +5 points of coverage.** Real, but modest. The synthetic doubling of range doesn't carry over:
  real far tags are also blurred, unevenly lit and partly hidden.
- **Smoother tracks:** more real measurements and fewer guesses. With shaft lines, p90 jitter is down 10–50%
  on the sessions and impossible jumps drop from 0.61 to 0.36 per 100 frames.
- **No change on close footage.** The iPhone clips are identical, since their cubes are already big and ROI never
  triggers. On close stereo cube takes, mostly equal or slightly smoother (sword2_tipcube p90 33 → 25 mm with
  the point filters).
- **Cost: about 30% fewer frames per second** single-threaded (5.2 → 3.7). It searches only where cubes are missing,
  so the cost depends on the footage.

**An unexpected bonus, visible in the real-footage demo:** at mid distance many of the tags ROI recovers aren't
tiny. They're **blurred or partly covered by the hand**. The upscaled crop gives the detector's thresholding and
polygon steps more pixels to work with, which helps those too.

### Annotated videos (not in git: `export/roi_demo/`, made with `analysis/roi_demo.py`)

Left: ROI off. Right: ROI on, same frames.
- **Bar:** `MEASURED` (n tags, k from ROI) or `predicted only`, plus a running count of measured frames.
- **Yellow box:** an ROI window that found tags, with its upscale factor. **Grey box:** searched, nothing found.
- **Zoom inset:** the raw image around the cube, with tag outlines. Green = normal detection, yellow = recovered
  only by ROI.

| file | what it shows |
|---|---|
| `synthetic_walkaway_roi_off_vs_on.mp4` | rendered walk-away 1 → 4.2 m: at 2.5 m the left says "predicted only" (18/46 measured), the right is still measuring (45/46) |
| `session_20261127_170748_sword_1_roi_off_vs_on.mp4` | the 150 real frames with the biggest gain: 89 vs 77 measured, ROI recovering blurred and hand-covered tags |
| `session_20261127_171339_sword_2_roi_off_vs_on.mp4` | the far sword_2 (18% detected): +12 measured frames in the clip |

Make your own: `python analysis/roi_demo.py synthetic`, or
`python analysis/roi_demo.py session recordings/<session> --sword sword_1`.

## 6. Using it

```bash
make up ROI=1 RIGID=1                    # live
python -m shinai track --roi ...         # any tracker run
python analysis/sword_analysis.py --roi --rigid ...
make bench BENCH_CONFIGS=points,points+roi,rigid+adapt,rigid+adapt+roi
```

Every message reports `head.flags.roi` and `head.roi_tags` (tags this sword got from ROI re-detection in that frame).
The constants are at the top of `shinai/tracker.py`: `ROI_TARGET_PX` 160, `ROI_MAX_SCALE` 4, `ROI_MAX_AGE` 0.5 s,
`ROI_SIGMAS` 3, `ROI_MAX_HALF_PX` 400.
