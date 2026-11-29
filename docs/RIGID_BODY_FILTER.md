# The rigid-body filter, and measuring the distance between the cubes

This is a step-by-step guide to the math, for anyone who knows what a matrix and a derivative are.

- Code for part 1: `shinai/rigid_kf.py` (filter) and `shinai/tracker.py` (`--rigid`).
- Code for part 2: `calibration/measure_sword.py` (`make measure-sword`).
- Tests: `tests/test_rigid_kf.py`.

---

## Part 0: why change the filter at all?

The default tracker runs **two separate Kalman filters**: one for the base-cube centre `p1` and one for the
tip-cube centre `p2`. Each filter thinks its point is a lone particle flying at constant velocity. Nothing tells them
that they are 0.8 m apart on the same stick. That causes three problems.

| problem | what you see |
|---|---|
| The length isn't enforced | In the synthetic tests the two ends drifted up to **573 mm** away from the true length when one cube went missing. |
| Rotation isn't modelled | A cut is mostly the blade **turning** about the hands. A point filter predicts that the tip flies off in a straight line along the tangent. Over a 0.2 s gap at 6 rad/s that line misses by **553 mm**. |
| Spin of the cube is thrown away | A cube's measured *orientation* (which face points where) is only used for the spine direction, and is smoothed separately. |

The rigid-body filter is **one** filter for the **whole sword**:

```
state = ( p  : where the sword origin (base-cube centre) is            3 numbers
          R  : which way the sword points (a 3x3 rotation matrix)      3 degrees of freedom
          v  : how fast the origin moves                               3 numbers
          ω  : how fast the sword turns (angular velocity)             3 numbers )
```

Both ends come from this one state, so the sword can never stretch. A turning sword is predicted to keep
turning, so the tip follows the arc. In the gap test above that's a median error of **184 mm instead of 553 mm**.

---

## Part 1: the rigid-body Kalman filter

### 1.1 Describing a pose: p and R

The sword frame has its origin at the base-cube centre. `z` points along the blade toward the tip, and `y` points
out of the face with the smallest tag IDs (the spine). A **pose** is "where the origin is" (`p`) plus "which way
the axes point" (`R`). The columns of `R` are the sword's x, y and z axes written in world coordinates.

Any point fixed on the sword, at position `a` in sword coordinates, is at this world position:

```
x_world = p + R a
```

The tip cube is mounted at some fixed pose `T_tip = (R_t, t_t)` in the sword frame. Ideally `t_t = (0, 0, L)` and
`R_t = I`; part 2 measures the real values. So:

```
p1 = p                       (base-cube centre)
p2 = p + R t_t               (tip-cube centre)    -> |p2 - p1| = |t_t| = L, ALWAYS
```

### 1.2 Small rotations: the "hat", Exp and Log

Rotations are not vectors: you can't add two rotation matrices. The trick is that a **small** rotation can be
written as a 3-vector `θ`. Its direction is the axis and its length is the angle in radians.

- `[a]×` ("skew" or "hat") is the matrix that does the cross product: `[a]× b = a × b`.
- `Exp(θ)` turns the vector into a rotation matrix (Rodrigues' formula):
  `Exp(θ) = I + sin|θ|/|θ| [θ]× + (1 − cos|θ|)/|θ|² [θ]×²`
- `Log(R)` goes back from a rotation matrix to the vector (angle × axis).
- For small `θ`: `Exp(θ) ≈ I + [θ]×`, so `Exp(θ) a ≈ a + θ × a`.

The filter keeps a best guess `R̂` and describes its uncertainty as a small extra rotation `δθ` **in front of it**:

```
R_true = Exp(δθ) R̂
```

This is the "error-state" or "multiplicative" idea. The Kalman filter's covariance matrix `P` describes the
small error vector, not the matrix `R`. The error state has 12 numbers:

```
δx = [ δp (3), δθ (3), δv (3), δω (3) ]          P = 12 x 12 covariance of δx
```

### 1.3 Predict: constant velocity, constant spin

Between frames, `dt` apart, the sword is assumed to keep its velocity and its spin:

```
p ← p + v dt
R ← Exp(ω dt) R          (turn by angle |ω| dt about the axis ω)
v ← v ,  ω ← ω
```

How do the errors move? Linearise. A position error grows by the velocity error, `δp' = δp + dt δv`. For the
rotation, put the true values in: `Exp((ω̂+δω)dt) Exp(δθ) R̂ ≈ Exp(ω̂dt) Exp(δθ) R̂` plus a `dt δω` term. Moving
`Exp(δθ)` to the front of `Exp(ω̂dt)` rotates it: `Exp(ω̂dt) Exp(δθ) = Exp(Exp(ω̂dt) δθ) Exp(ω̂dt)`. So:

```
δθ' = Exp(ω dt) δθ + dt δω
```

As one matrix:

```
      | I   0         dt·I  0    |
F  =  | 0   Exp(ω dt) 0     dt·I |        P ← F P Fᵀ + Q
      | 0   0         I     0    |
      | 0   0         0     I    |
```

**Process noise Q.** Real swords accelerate. Treat the unknown acceleration as random ("white noise") with spectral
density `q`. Over `dt` that spreads position and velocity together as:

```
Q_pair = q · | dt³/3  dt²/2 |      (times I3), once for (p, v) with q_a, once for (θ, ω) with q_α
             | dt²/2  dt    |
```

- `q_a = 200 m²/s³` is the same as the point filters; a cut reaches about 100 m/s².
- `q_α = 500 rad²/s³` is the angular version.

Bigger values follow sudden starts and stops faster but give noisier velocities. That trade-off can't be avoided.
At 30 fps with 1° of orientation noise per frame, `q_α = 500` gives about 1–2 rad/s of noise on `ω`, and
`q_α = 20` gives about 0.5 rad/s. Higher frame rates shrink the noise; it scales roughly with `dt^(1/4)`. (These
are measured in `tests/test_rigid_kf.py` and the comparison runs.)

### 1.3b Coasting: the damped predict, which also drives the ghost

Constant twist is right **between** frames. It's wrong for a **gap**: a cut that loses the camera would spin
forever. So once no measurement has arrived for `COAST_GRACE` = 0.05 s, the predict step switches to a
**damped twist**. Velocity and spin decay like a fencer braking:

```
v(t) = v₀ e^(−t/τ_v),   ω(t) = ω₀ e^(−t/τ_ω)            τ_v = 0.15 s, τ_ω = 0.10 s
p   += v₀ τ_v (1 − e^(−dt/τ_v))                          (closed form: exact for any dt)
R    = Exp(ω₀ τ_ω (1 − e^(−dt/τ_ω))) R
F    : the dt in the p-v and θ-ω blocks becomes τ(1 − e^(−dt/τ)), and the v and ω blocks become e^(−dt/τ)
```

So a 10 rad/s cut that is lost carries on about 57° (`ω τ_ω`) along its arc and then settles. That's the
"trajectory and approximate pose while the cameras have lost it".

The **noise** while coasting is that of a sword being held or moved normally, not a peak cut: a damped velocity
process with steady spread `σ_v = 1 m/s`, `σ_ω = 3 rad/s` (`q = 2σ²/τ`). The spread is **bounded** by what a
fencer can do: at most arm's reach (0.8 m) for position and 90° for orientation. Long predictions are split into
1/60 s sub-steps.

Measured on a lost spin, the tip 1-sigma is 0.1 m after one frame, 0.37 m after 0.1 s, 0.96 m after 0.5 s, and
reaches the bound after about 1–2 s.

**The ghost is this prediction.** For up to 8 s after the last measurement, the tracker keeps sending the filter's
predicted pose, with `head.source = "ghost"`, `valid = false`, `head.ghost_age`, and the growing sigmas in
`head.kf`. The viewers draw it pale blue, with:
- opacity from the tip sigma: 30 mm is fairly solid, 1 m is faint;
- the predicted path, from the same equations (`shinai/ghost.py`);
- its 2-sigma bubbles.

If the stream stops completely (camera or tracker offline), or with the point filters, the viewer continues from
the last message with the same damped equations.

### 1.4 Update with a cube pose

Each frame, a cube that was seen gives a measured pose `(R_m, t_m)` in the world, from stereo Kabsch or from mono
PnP with refinement. The cube's mount on the sword is `(R_c, t_c)`: the identity for the base cube, `T_tip` for
the tip cube. If the state were perfect:

```
predicted position   t_m ≈ p + R t_c
predicted rotation   R_m ≈ R R_c
```

The **residual** `y` is measurement minus prediction. Rotation residuals use Log:

```
y = [ t_m − (p̂ + R̂ t_c)              ]   (3, metres)
    [ Log( R_m (R̂ R_c)ᵀ )            ]   (3, radians: the small rotation that takes the prediction to the measurement)
```

**Jacobian H.** How much does `y` change for each small error? With `R = Exp(δθ) R̂` and `a = R̂ t_c`:

```
p + R t_c ≈ p̂ + δp + a + δθ × a  =  p̂ + a + δp − [a]× δθ
```

So the position rows are `[ I, −[a]×, 0, 0 ]`, and the rotation rows are `[ 0, I, 0, 0 ]`.

The `−[a]×` term is the key point. A **tip-cube** measurement, 0.8 m from the origin, constrains the blade
**direction** through the lever arm. It does that directly, without first converting the tip pose into a base pose,
which would blow the tip's 1° of orientation noise up into 14 mm of base position noise.

The rest is the textbook Kalman update:

```
S = H P Hᵀ + R_noise            R_noise = diag(σ_p² ×3, σ_θ² ×3)   (σ_p 3 mm stereo / 12 mm mono, σ_θ 1° / 2.5°)
K = P Hᵀ S⁻¹
δx = K y
p += δp ;  R ← Exp(δθ) R ;  v += δv ;  ω += δω          (put the correction into the state)
P ← (I − K H) P (I − K H)ᵀ + K R_noise Kᵀ              (Joseph form: P stays symmetric)
```

**Orientation gate first.** In mono footage, a cube with only one flat face visible sometimes comes back with its
orientation **flipped**: the same tag corners fit two mirror-image poses. The position is still fine. On iPhone clip
IMG_7608 those flips were 100–145°. Fusing one makes the filter believe the sword spun 140° in a frame, so `ω`
jumps to tens of rad/s; in the first version, the tip-speed p95 was **50 m/s**. So the rotation residual is tested
**on its own** first. If it is more than 35° away, or fails its own chi-square(3) test against
`P_θθ + σ_θ² I`, only the **3 position rows** are used for that frame. As a second safety net, `|ω|` is capped at
30 rad/s. A 0.8 m kendo blade's tip tops out around 20–25 m/s.

**Re-anchoring, so the gate can't lock the filter out.** A gate that rejects everything that disagrees with the
filter can trap it. If the filter's own orientation is wrong, for example after it drifted while coasting, every
correct measurement looks like an outlier. Without a way out, the orientation uncertainty grows without limit and
the blade keeps spinning around the base. That happened on a live-session replay: 700° of orientation sigma.

So rejected orientations are remembered. If the last 3, within 0.3 s, **agree with each other** to within 15°,
they aren't random flips: the filter is what's wrong. It then takes the measured orientation, sets `ω = 0`, and
resets the orientation and spin uncertainty. Real mono flips are sporadic and come between good frames, so they
don't trigger this.

**Unmeasured tip mount.** If a sword's tip cube has never been measured (no `T_base_tip_mm`, like sword_1 so far),
its twist is unknown. sword_2's turned out to be −98°. Fusing that tip cube's orientation would fight the base
cube's, so such a tip cube contributes **position only** (with the lever-arm Jacobian). The blade direction then
comes from the base cube and from the positions of both ends.

**Gate.** If `yᵀ S⁻¹ y` (the Mahalanobis distance) is above 22.5, the measurement is rejected as an outlier; that's
the chi-square limit for 6 numbers at p = 0.001. If that happens four times in a row, the track itself was wrong,
so the filter restarts from the measurement. If nothing has been measured for 0.25 s, the next measurement also
restarts it.

### 1.4b How confident is each measurement, and how confident is the prediction?

The first version used one fixed number per pose type (stereo 3 mm, mono 12 mm) and process noise sized for the
hardest cut. Real footage showed this was badly balanced. The **normalised innovation squared**
`NIS = yᵀ S⁻¹ y` of a 3-number measurement should average about 3 (median 2.37) in a consistent filter. It was
about **0.00**: the filter was so unsure of its own prediction that it accepted every detection almost blindly,
good and bad alike. Two changes (`noise='adaptive'`, the default; `--fixed-noise` gives the old behaviour):

**1. Each detection gets its own covariance, from how it was seen** (`Tracker._meas_noise`):

```
s_px  = max(0.5, reprojection rms of the cube fit) / sqrt(tags in the fit / 2)
sideways  σ_lat = Z s_px / f                                  (a pixel at distance Z)
depth     mono:   Z² s_px / (f · cube size)                   (from the cube's apparent size)
          stereo: combined with  Z² s_px / (f · baseline)     (from disparity)
R = σ_lat² I + (σ_depth² − σ_lat²) ℓ ℓᵀ                       (ℓ = line of sight: an ellipsoid)
orientation σ_θ = s_px Z / (f · cube size)
```

So a close, sharp, multi-tag stereo cube gets a ~1 mm ball, and a far mono cube gets a long needle along the line of
sight. The viewers draw exactly these ellipsoids.

**2. Adaptive process noise.** `q_a`, `q_α` are now the **maximum** (a hard cut). A scale in [0.0005, 1] follows the
innovations after each accepted cube measurement, using the larger of the position and orientation NIS:
`scale ← scale · (NIS/2.37)^0.8` when it is above target (rise fast: a cut spinning up), `^0.15` below it (settle
slowly). If a measurement fails the gate while the scale is low (a cut just started), the withheld process noise is
put back, the scale goes to 1, and the update is retried once. That's the "maneuver" counter in `head.kf`, next to
`q_scale`. (A symmetric `^0.3` with the low floor lagged a continuously accelerating synthetic cut: tip 9 → 29 mm.
The asymmetric rule brings it back to 9.4 mm.)

Measured on 800 frames each (`--rigid --shaft-lines`, tip second difference, median / p90):

| source | fixed noise | adaptive (default) |
|---|---|---|
| iPhone 7608 (mono, close) | 4.6 / 20.0 mm, 78% tracked | **3.4 / 15.6 mm**, 79% |
| iPhone 7606 (mono, close) | 7.8 / 42.9 mm | 6.8 / 47.6 mm |
| session 171339 sword_1 (stereo) | 55.5 / 253 mm | 51.5 / 225 mm |
| session 171339 sword_2 (far) | 67.2 / 554 mm | 70.3 / 455 mm |
| session 165235 sword_1 | 31.6 / 286 mm | 39.1 / 265 mm |
| session 165235 sword_2 | 33.6 / 113 mm | 32.5 / 102 mm |

Mostly better, especially the spikes (p90), but not everywhere: medians got worse on session 165235 sword_1 and the
p90 on iPhone 7606. The median NIS rose from about 0.00 to 0.07–0.08 on the iPhone clips and stays about 0.02–0.03
on the live sessions. So the filter is still cautious: at 30 fps the velocity can't be pinned down better. On the
sessions the remaining jumps come from track restarts and far-away orientation, not from the noise balance.
`analysis/tune_noise.py` prints the NIS by detection type and distance for any footage.

### 1.5 Update with a shaft line (partial measurement)

The shaft-line RANSAC (`shinai/lines.py`) finds the bamboo's centreline in an image. A line in an image is a
**plane through the camera**, `n · x + d = 0`, and the blade axis lies in it. Each end of the axis,
`a_s = p + R (0, 0, s)` with `s` equal to 0 or L, must satisfy:

```
h = n · (p + R s e_z) + d = 0          H = [ nᵀ,  −nᵀ [R s e_z]× , 0, 0 ]      (1 number per end)
```

This pins the sword **sideways** in that view. It says nothing about where the sword is along the line of sight,
along the blade, or how much it has rolled. The rigid state keeps everything else consistent while the line holds
the sideways part.

### 1.5b Motion blur as a velocity measurement (`--blur`, `BLUR=1`)

When the sword moves fast, the tags blur and stop decoding, but the blur itself measures the speed. During the
exposure `t_exp`, a point moving across the image at `u` px/s smears into a streak `L = u · t_exp` px long. So:

```
speed across the line of sight = L / t_exp · Z / f          (m/s)
```

**Measuring L** (`shinai/lines.measure_blur`): brightness profiles are taken across the shaft at 9 points along it,
on the shaft found by the line finder or, if a blurred shaft has no crisp edges, the predicted one. A band of
width D (the bamboo, `2 f r / Z` px) smeared by a box of length L has two regimes:
- **L < D:** the two edges become ramps. Each ramp's gradient is a box of width L, and its equivalent width
  (Σ|g| / peak|g|) is `√(L² + w0²)`, where w0 ≈ 2.5 px is a sharp edge's own width.
- **L > D:** the edges merge into one smeared band. Its area (contrast × D) is conserved while its peak drops by
  D/L, so area / peak = **L exactly**.

A straight-line fit `L(s) = a + b·s` along the blade separates the two ends. Different blur at the base and the
tip means spin.

**The measurement.** Only motion **across** the shaft blurs it, and in 3-D that direction is the normal `n` of the
plane through the camera and the shaft. For the blade point `s` metres from the origin:

```
h = n · (v + ω × R s e_z)          H_v = nᵀ,  H_ω = −nᵀ [R s e_z]×          (one number per point, 2 points per eye)
```

Blur has no arrow on it, so the direction comes from the filter's prediction. If the blur says "fast" but the
prediction is near zero, the measurement is skipped. A velocity update stops the coasting brake (the filter is
still seeing motion), but it is not a position fix, so the sword can still be reported as lost.

**Exposure.** Use `--exposure-ms` if known; for example, set it fixed on the USB camera with v4l2
`exposure_time_absolute`. Otherwise it is **learnt**: on frames where a cube was measured and a blade point clearly
moves (> 0.8 m/s), `t_exp = L Z / (f |predicted velocity|)`, and the median of the last 60 is used. This also
absorbs any constant bias of the blur estimate. On iPhone clip IMG_7608 it learnt **26.4 ms**, plausible for indoor
30 fps (1/30–1/40 s).

**Tested** (`tests/test_blur.py`, frames that integrate the whole exposure):
- blur length within 25% from 1 to 8 m/s (4.6 / 4.3 px at 1 m/s, 13.8 / 17.0 at 4 m/s, 33.5 / 34.1 at 8 m/s);
- 0.3 s with no position: with blur the speed stays at 2.00 m/s, without it the coasting model brakes to 0.38;
- in the tracker, 32 measurements read 0.77 of the true velocity along `n` (a scale that the learnt exposure
  absorbs).

**On real footage (IMG_7608) the effect is small so far:** 85 blur updates, but only 5 in frames with no cube.
When the cubes are lost here, the prediction is usually already too far off to find the shaft. It matters most
for stereo or fixed cameras with a known exposure, and for short dropouts in the middle of a cut.

### 1.6 Outputs

```
p1 = p,   v1 = v
p2 = p + R t_t,   v2 = v + ω × (R t_t)         (tip velocity = origin velocity + spin × lever arm)
spine = R e_y
```

The message has `head.filter = "rigid"`. To turn it on: `python -m shinai track --rigid ...`, `make up RIGID=1`,
`make fpv RIGID=1`, or `python analysis/sword_analysis.py --rigid ...`.

---

## Part 2: can calibration measure the distance between the cubes? Yes.

### 2.1 What we want

`T_tip` is the pose of the tip cube in the base-cube frame. It contains:

- the **length** `L = |t_t|`, the centre-to-centre distance that `p2` depends on;
- the **sideways offset** `(t_x, t_y)`, if the tip cube isn't exactly on the axis;
- the **tilt and twist** `R_t`: is the tip cube's "spine face" on the same side as the base cube's?
  - This matters when **only the tip is visible**. The spine direction then comes from the tip cube, through `R_t`.
  - If the model assumes `R_t = I` but the tip cube is mounted twisted, the reported spine is wrong by that angle.

### 2.2 The direct measurement: one frame

In any frame where **both** cubes are found:

```
T_cam_base   (pose of the base cube seen by the camera)
T_cam_tip    (pose of the tip cube seen by the camera)

T_base_tip = T_cam_base⁻¹ · T_cam_tip           <- the camera pose cancels out
```

That's the "closure" of the loop camera → base → tip → camera. No world frame, rig or hand-eye equation is
needed, because both cubes are in the **same** image. (Compare hand-eye calibration, `A X = X B`, which is needed
when the two things are never seen together. See `docs/CALIBRATE_WITH_SHINAI.md`.)

### 2.3 Why one frame isn't enough: the lever arm

One frame's estimate is noisy. The base cube's orientation is only known to about 1–3° (it's 9 cm across). The tip
is 0.8 m away, so a 2° error moves the inferred tip **sideways** by `0.8 m × tan 2° ≈ 28 mm`. The *length* is much
better, because along the blade the angle error barely matters (`L·(1 − cos 2°) ≈ 0.5 mm`). Depth errors in mono
PnP add more.

Measured on the sword_2 turnaround, 180 frames:

| per-frame closure | median | spread (MAD) |
|---|---|---|
| along the blade (z) | 814.6 mm | 19 mm |
| sideways x | 5.6 mm | 25 mm |
| sideways y | 47.6 mm | 55 mm |
| twist about the blade | −100.9° | 10° |

So: average many frames, and do it properly.

### 2.4 Robust average, then bundle adjustment

**Step 1, robust start.**
- Translation: the median of all per-frame translations. Frames more than 4 MADs from it are dropped; that was 62
  of 180, mostly mono-only poses.
- Rotation: the **chordal mean**. Add up the rotation matrices, then snap the sum back to the nearest rotation with
  an SVD: `U Vᵀ` from `ΣR = U S Vᵀ`, with the sign fixed so the determinant is +1.

**Step 2, bundle adjustment (BA).** Don't average the poses; go back to the **pixels**. The unknowns are:

```
x = [ pose of the base cube in frame 1 (6), ..., in frame N (6),  T_base_tip (6) ]          6N + 6 numbers
```

The residuals are every tag corner of both cubes, in every eye, in every frame:

```
r = project( T_cam_base(k) · X_corner ) − pixel                     (base-cube corners)
r = project( T_cam_base(k) · T_base_tip · X_corner ) − pixel        (tip-cube corners)
```

`project` is the calibrated pinhole camera with lens distortion. For the right eye the point is first moved by the
stereo extrinsics `T21`. The solver minimises `Σ ρ(r²)` with a soft-L1 robust loss, so a few bad corners can't pull
the answer (`scipy.optimize.least_squares`). The Jacobian is **sparse**: frame k's pixels depend only on frame k's
pose and on the shared `T_base_tip`. That keeps it fast, about 4 s for 118 frames.

Why it beats averaging:
- It weights each frame by how much it actually constrains `T_base_tip`. A frame where the tip is seen in stereo
  with 3 faces counts for more than a far, blurry, mono one.
- It uses all the corners at once, instead of trusting each frame's separately fitted pose.

**Step 3, how sure are we?**
- **Covariance.** At the solution, `Cov(x) ≈ s² (JᵀJ)⁻¹`, where `s²` is the residual variance per degree of
  freedom. The 6×6 block for `T_base_tip` gives σ of the length: `σ_L² = gᵀ Cov_t g` with `g = t/|t|`.
- **Split halves.** Solve again with only the odd frames and only the even frames. If the answers differ much more
  than σ, something isn't rigid (bamboo flex) or the calibration is off.

### 2.5 Result for sword_2 (turnaround take, old camera, calibration v2)

```
frames with both cubes  180 (118 after outlier rejection, all used in the BA)
reprojection rms        22.06 px at the robust start -> 2.22 px after the BA
length                  810.3 mm  ± 2.4 mm (1σ, BA)    split halves 806.6 / 807.0 mm
along the blade         808.8 mm
sideways                48.2 mm (x 3.2, y 48.1)       <- see below
tip cube                tilted 1.3°, TWISTED −97.7° about the blade
model before            812 mm, straight, no twist
```

What this means:

- **Length: confirmed.** 810 ± ~3 mm against the provisional 812 mm.
- **Twist: real, and it matters.** The tip cube's smallest-ID face points about 98° around the blade from the base
  cube's. Per frame it's −101° ± 10°, very consistent. Until now, a frame where only the tip was seen reported the
  spine **about 98° wrong**. Storing `T_base_tip_mm` fixes that, for both filters.
- **Sideways 48 mm: treat with care.** Per frame it scatters ±55 mm. Only 8 frames had both cubes in stereo, and
  those say about 12 mm. The 2.2 px BA residual, three times the 0.7 px of the cube calibrations, suggests the
  bamboo **flexes** during the turnaround, which a rigid model can't capture. Check it with a ruler: is the tip
  cube's centre on the shaft axis?
  **What's stored in `swords.json`:** the measured length (810.3 mm) and the measured rotation (twist and tilt). The
  tip centre is kept **on the axis**; the 48 mm is not stored until a supported re-take or a ruler confirms it.
- **Not measured: sword_1.** No take shows both of its cubes; live sessions are too far, and the iPhone first-person
  clips never show both. Film a turnaround of the whole sword at 0.5–1.5 m (`make record NAME=sword1_turnaround_full`),
  then run:

  ```bash
  make measure-sword SWORD=sword_1 VIDEO="video:recordings/<take>/video.avi,sbs" CAL=calibration/stereo.json        # look
  make measure-sword SWORD=sword_1 VIDEO="video:recordings/<take>/video.avi,sbs" CAL=calibration/stereo.json WRITE=1  # save
  ```

  `WRITE=1` stores `length_mm` and `T_base_tip_mm` in `shinai/config/swords.json` and re-exports the C++ YAML.
  Use the calibration that was current **when the video was taken**.

### 2.6 How to film for a good measurement

- **Both cubes in view the whole time,** 0.5–1.5 m from the camera; nearer means bigger tags, which means better poses.
- **Turn the sword slowly** through a full turn about its axis, and tilt it a bit. Different faces give different
  lever-arm directions, so the sideways errors average out instead of piling up in one direction.
- **Hold it still-ish and support both ends** if you can, for example resting on two stands. A hand-held,
  cantilevered shinai sags and flexes by centimetres.
- **Stereo beats mono.** A mono pose's depth error is the dominant error along the line of sight.

---

## Part 3: rigid vs points on real footage

iPhone 15 Pro, first-person clip IMG_7608 (1586 frames, mono, landscape calibration, shaft lines on, sword_2 with the
measured length and twist):

| filter | tracked | length (p5–p95) | tip jitter | tip speed p95 |
|---|---|---|---|---|
| two point filters | 72% | 810–826 mm | 5.4 mm | 2.7 m/s |
| rigid body | 71% | **810–810 mm** | 5.6 mm | **2.0 m/s** |
| rigid body, before the orientation gate | 70% | 812–812 mm | 10.4 mm | 50.9 m/s ✗ |

Synthetic stereo swing (`tests/test_rigid_kf.py`):

| case | points | rigid |
|---|---|---|
| normal swing: p1 / p2 error, tip-velocity error | 2.6 / 9.4 mm, 0.15 | 2.6 / 9.5 mm, 0.13 |
| base cube hidden: worst length error | **573 mm** | 0.01 mm |
| 0.2 s gap at 6 rad/s: predicted tip error | 553 mm (even with exact velocity) | 184 mm (median of 10 noise seeds) |

To sum up:
- **The length is exact.**
- **The sword stays whole** when one cube is hidden.
- **Gaps follow the arc** of a cut instead of a straight line.
- **The tip speed is calmer** (it comes from `ω × lever arm`).
- **The weak spot:** `ω` is noisy at 30 fps (section 1.3), so use the highest frame rate the camera allows.
- **Far cubes:** in a live session with sword_2 at 2–4 m, the rigid filter's tip jitter was 108 mm against 77 mm
  for the point filters (median second difference; sword_1, nearer, was 35 mm for both). A far cube's orientation
  is less certain than the fixed `σ_θ`, and the 0.8 m lever arm magnifies that at the tip. Planned improvement:
  make `σ_θ` grow with distance, roughly `σ_px · Z / (f · cube size)`.
- **Not yet in the C++ port.** It still runs the point filters and doesn't read `T_base_tip_mm`.
