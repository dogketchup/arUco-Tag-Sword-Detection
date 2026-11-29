# What's in the demo video

File: `export/full_demo/shinai_full_demo_6627287.mp4`. It is 1920×1080, 1 min 56 s long and not in git. It was built by
`python analysis/full_demo.py` at commit 6627287.

**Tracker settings.** The tracker ran with `--rigid --roi --shaft-lines`:
- the rigid-body Kalman filter,
- ROI re-detection,
- shaft-line measurements,
- adaptive measurement confidences (these are on by default).

**What it shows.** Two shinai carry ArUco cubes. The camera images give the cube poses, and a Kalman filter fuses them.
The result drives a MuJoCo model of each sword. When a sword is lost, the filter keeps predicting it; the video draws
that prediction as the "ghost".

## Timeline

| time | segment | what to watch |
|---|---|---|
| 0:00–0:03 | Title card | Commit, flags and screen layout |
| 0:03–0:31 | **Live stereo, session 171339** (card, then 25 s) | Both fencers. sword_1 is held steadily and tracked almost the whole time. sword_2 drops in and out, and the ghost covers the gaps. |
| 0:31–0:59 | **Live stereo, session 165235** (card, then 25 s) | sword_2 is tracked well. sword_1 is pointed at the camera and is mostly lost, so you see a long ghost whose uncertainty grows. |
| 0:59–1:32 | **iPhone first person, IMG_7608** (card, then 30 s at 0.25×) | One sword held by the camera wearer: guard, then a cut, with the phase label at the top |
| 1:32–1:50 | **ROI re-detection off vs on, session 170748** (card, then 15 s) | The same frames side by side, with a running count of measured frames |
| 1:50–1:56 | Legend card | What every colour and shape means |

The live sessions play at the real capture rate, which is about 7.5–8.5 fps. That rate is shown in yellow at the top
left of each frame. Motion looks choppy because that is the real rate, not because frames were dropped.

## Screen layout (the two live sessions)

```
+--------------------------+--------------------------+
| left camera, annotated   | right camera, annotated  |   header: frame, time, and each sword's state
+--------------------------+--------------------------+
| MuJoCo from the camera's | MuJoCo orbit view, with  |
| own pose (should line up | the per-sword filter     |
| with the image above)    | readout and a legend     |
+--------------------------+--------------------------+
```

**Header.** The header shows each sword's state for this frame: green when the sword was measured, red for `lost`, and
`predicted` or `ghost` when the filter is running without data. The state names the evidence the update used:

| state | meaning |
|---|---|
| `stereo` | The same tags were decoded in both eyes and triangulated. This is the most accurate. |
| `mono` | Tags decoded in the left eye only; pose from one view |
| `mono2` | Tags decoded in the right eye only; pose from one view |
| `+contour` | The cube's outline added box corners to the measurement |
| `+line` | The shaft's edge lines were added as a direction constraint |
| `line` / `contour` alone | No tags were decoded, but that cue still constrained the pose |

**Camera panels.**
- Green outlines and ids: decoded tags.
- Small RGB axes: each cube's pose.
- Yellow lines: the detected shaft edges.
- Thick coloured line with a red dot: the sword's spine from base to tip.
- Rectangles labelled `ROI x1.5` etc.: ROI search windows. Yellow means the window found tags; a thin grey box means it
  found nothing.
- Large light-blue ellipse: the Kalman filter's predicted 3σ region, i.e. where the cube should be. It gets big when the
  sword hasn't been seen for a while.

**MuJoCo readout** (orbit view, one line pair per sword). Example: `sword_2 [rigid] mono+line |v2| 1.2 m/s / sig base 9 /
tip 7 mm |w| 0.5+-2.5 rad/s innov d2 2.6 flips rejected 1`.

| field | meaning |
|---|---|
| `[rigid]` | One rigid-body filter tracks the whole sword, so the length can't drift |
| `\|v2\|` | Tip speed |
| `sig base / tip` | 1σ position uncertainty of each end |
| `\|w\|` | Angular speed ± its σ |
| `innov d2` | How surprising the last measurement was, as a squared Mahalanobis distance (NIS). Around 3 is normal; above about 16 the measurement is gated out. |
| `flips rejected` | Single-camera planar poses that came out flipped and were discarded by the orientation gate |

**MuJoCo 3D view.**
- Gold sword: the tracked pose.
- Pale-blue sword: the ghost, i.e. the filter's prediction while the sword is not seen.
- Yellow bubbles: the 2σ uncertainty of each end. They grow while coasting.
- Green and red arrows: base and tip velocity. Magenta: spin.
- Measurement ellipsoids: cyan = stereo tags, blue = mono tags, orange = cube contours.
- Green slab: a shaft-line constraint. Red: a measurement rejected by the gate.

## Segment by segment

### 1. Session 171339 – both fencers (0:03–0:31)

Statistics for the 25 s shown, from the recorded stream (194 frames):

| | measured | ghost | lost | tip σ (median) |
|---|---|---|---|---|
| sword_1 (left fencer) | 99% | 0 frames | 0 | 4 mm |
| sword_2 (right fencer) | 20% | 73 frames (5 episodes, longest 3.6 s) | 59 frames | 7 mm when valid |

**sword_1.** It is close to the camera, so its cube is large and decodes in almost every frame. The state cycles
through `stereo`, `stereo+contour` and `mono+contour` as the cube turns. The MuJoCo sword sits on top of the real one
in the camera-pose view.

**sword_2.** It is further back and its cube is often edge-on, so many frames have no decodable tag. Each time it drops
out, the pale-blue ghost carries on along the predicted path and its bubbles grow. When tags come back, the gold sword
snaps back with tight bubbles. Some frames are `line`-only: no tags decoded, but the shaft edges still constrained the
direction. At about 0:25 both swords are tracked at once (sword_1 `stereo`, sword_2 `mono+line`).

**Known gaps.** Around 0:09 (frame 43), sword_2 is plainly visible in the right fencer's hands but reported `lost`. Its
cube is about 20 px wide and nearly edge-on there, below what the detector can decode. ROI upscaling helps only when
the filter still has a recent prediction to aim at.

### 2. Session 165235 – one good sword, one lost sword (0:31–0:59)

Statistics for the 25 s shown (195 frames):

| | measured | ghost | lost | tip σ (median) |
|---|---|---|---|---|
| sword_1 | 8% | 148 frames (2 episodes, longest 7.9 s) | 22 | 8 mm when measured |
| sword_2 | 93% | 7 frames (longest 0.7 s) | 1 | 5 mm |

**sword_2.** It is tracked through the whole segment, mostly `mono+contour` and `stereo+contour`, with shaft lines when
the blade is side-on. This is what good tracking looks like: small bubbles, a low `innov d2`, and the MuJoCo sword
matching the image.

**sword_1.** It is held pointing almost straight at the camera, so its cube is foreshortened and rarely decodes. This
segment is mainly a demonstration of the ghost.
- After a short measured stretch, the filter coasts.
- Velocity is damped, so the ghost slows and stops instead of flying off.
- The 2σ bubbles keep growing.
- Toward 8 s the readout shows a tip σ above a metre: the filter is honestly reporting that it no longer knows where
  the tip is.
- At 8 s without data (`GHOST_MAX`), the ghost is dropped and the readout changes to `sword_1: no data` (around 0:42).

That is the intended behaviour: the ghost is a best guess with an explicit confidence, not a claim, and it has a hard
time limit.

### 3. iPhone first person, IMG_7608 (0:59–1:32)

**Layout.**
- Top bar: clip time, playback speed, the detected phase (`GUARD chudan`, then the cut with tip speed), blade angle,
  and the tracking state (`mono+line` most of the time).
- Left: the phone footage. The cube is on the handle, near the camera, and the blue line is the tracked spine running
  out to the red tip dot.
- Right: MuJoCo from the phone's pose (top) and the orbit view (bottom).

**What happens.** This is the 7.5 s of real time (shown at 0.25×) that scored best for stable tracking. The tracker
starts in a still guard at chudan, about −1° blade angle. It then follows the cut, with the tip at about 0.9–2.9 m/s.
It has a single camera but the cube is close: tip σ stays at 2–6 mm, and only one flipped planar pose had to be
rejected.

This is the main finding from the export pass: **first-person mono footage tracks better than the wall-mounted stereo
camera**. The cube is always large and well lit.

The MuJoCo panels are small in this layout. Read the numbers from the top bar.

### 4. ROI re-detection, off vs on (1:32–1:50)

**Setup.** Session 170748, sword_1, played at 10 fps.
- The left half is the tracker without ROI re-detection; the right half is with it.
- Both process the same frames from the start of the recording, so before this window their state is identical.
- The insets magnify the same spot on both sides: green outlines are tags found by the normal detector, yellow ones
  were recovered only by the upscaled ROI search.

**How it works.** When the filter has a recent prediction, the tracker projects it into the image. It takes the
covariance ellipse (light blue) as the search window and upscales that crop until a cube would be about 160 px wide.
Then it runs the detector again on the crop. Small cubes that were too small to decode become decodable.

**Result in this clip.**

| | measured frames |
|---|---|
| ROI off | 89 / 148 |
| ROI on | 98 / 148 |

That is +9 measured frames, or about 6 points. This window was picked as the one where ROI gains the most, so it is a
best case. Over the full benchmark the gain on real far swords is 1–5 points of coverage (see
`benchmarks/BENCHMARK_837d00db00.md`). ROI doesn't help when the cube is close, which is most frames.

### 5. Legend card (1:50–1:56)

This is the legend from the tables above, plus pointers to `docs/RIGID_BODY_FILTER.md` (the filter maths) and
`docs/ROI_REDETECTION.md` (the ROI maths).

## Known issues visible in the video

Fixed in this version (`6627287`, compared with the first cut `9ecf675`):
- The ROI card and `docs/ROI_REDETECTION.md` called the predicted ellipse orange; it is light blue. In the video,
  orange only means contour measurements in MuJoCo.
- The renderer's fallback ghost could outlive the tracker's 8 s limit (the first cut showed `GHOST 9.06s`). Both the
  renderer and the live viewer now count the total time without data.

Still open:

- **sword_1 calibration is assumed.** Its length (880 mm) and tip-cube twist are not measured; only sword_2 has been
  calibrated (810.3 ± 2.4 mm). So sword_1's tip is less trustworthy than sword_2's.
- **Two swords are tracked at the same time only part of the time.** Across the full sessions, both are valid in 23–49%
  of frames.
- **The capture rate is about 8 fps** at the stereo resolution used. Fast cuts span only a few frames, which is why the
  filter's prediction matters.

## Rebuilding

```bash
python analysis/full_demo.py                   # full re-render at the current commit (several minutes)
python analysis/full_demo.py --skip-render     # reuse the existing renders, only re-assemble (tracker code unchanged)
```
