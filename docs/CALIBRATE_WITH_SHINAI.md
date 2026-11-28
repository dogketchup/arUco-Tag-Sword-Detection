# Using the shinai as a calibration target: a guide for humans

*No computer vision background needed. Each section starts with the idea in plain words and ends with the commands.*

---

## 1. What "calibrating a camera" means

A camera turns the 3D world into a flat picture. To turn the picture **back** into 3D (where the sword is, how
fast the tip moves), the software needs to know exactly how the camera does that. Three numbers sets describe it:

| term | plain meaning | what it looks like if you get it wrong |
|---|---|---|
| **focal length** `f` (pixels) | how "zoomed in" the camera is | distances come out too big or too small |
| **principal point** `cx, cy` | the pixel the lens points straight through (usually near the image centre) | things drift off sideways |
| **distortion** `k1, k2` | how much the lens bends straight lines (wide lenses bend a lot) | straight swords look curved; positions near the edges are wrong |

Together these are the camera's **intrinsics**. They belong to the camera and lens, not to the scene. So you
calibrate once per camera, per zoom setting, and per video size.

For two cameras (our stereo camera) there's one more piece: **where camera 2 sits relative to camera 1**
(the 60 mm baseline). Those are the **extrinsics**.

---

## 2. How calibration works: show it something you know exactly

You can't measure `f` with a ruler. Instead, you show the camera an object whose **exact shape you know**,
from many angles. The software asks: *"What focal length, centre and distortion would make this known object
look exactly like it does in every photo?"*, and solves for them.

| classic target | what is known | used here for |
|---|---|---|
| checkerboard (Zhang's method, 2000) | corner positions on a flat sheet | the textbook way |
| MeshCalibrate corner rig (Target 1) | 12 ArUco tags on three 100 mm faces | the stereo camera (`make calibrate`) |
| **the shinai's base cube** | **16 ArUco tags on four faces, positions measured to < 1 px** | **any other camera (the iPhone)** |

**Every ArUco tag gives 4 corners with an ID**, so the software knows *which* 3D corner each pixel is. That's why
tags work better than a plain checkerboard: they're still useful when partly hidden, at an angle, or moving.

---

## 3. Why the shinai can be a target

A target is only as good as your knowledge of its shape. When the cubes were first glued, nobody knew exactly
where each plate sat. Measuring that was the **turnaround step** (`capture/solve_cube.py`):

1. You rotated the cube slowly in front of the already-calibrated stereo camera.
2. A **bundle adjustment** (one big least-squares fit) found where each plate is on the cube **and** where the
   cube was in every frame, at the same time, making every tag corner line up with the image. The result:
   0.7–0.8 px error and plates square to about 1°.
3. That geometry is stored in `shinai/config/swords.json` (`T_cube_plate_mm` for every plate).

After that, the base cube **is** a precision 3D target: 16 tags, 64 corners, on four faces at right angles. That's
even better than a flat checkerboard, because a 3D target pins down the focal length from a single view.

---

## 4. Doing it: calibrate a new camera with the shinai

**You need:** the sword whose cubes are measured (sword_1 or sword_2), and the camera to calibrate.

1. **Lock the camera settings.** Use the same lens or zoom (on iPhone: pick 1× or 0.5× and don't pinch-zoom),
   the same resolution, and the same orientation (portrait or landscape) you'll use later.
2. **Film the base cube for 30–60 s:**
   - hold it so **two faces show at once** (cube turned about 45° to the camera); one face alone tells the
     software less;
   - move it **all over the picture**: centre, every corner, every edge. Distortion lives at the edges;
   - vary the distance: close (30 cm) and as far as the tags still look sharp;
   - move slowly, because blurred tags are useless. Good light helps the camera use short exposures.
3. **Copy the video to the computer** (an iPhone over USB: see section 7), then run:
   ```bash
   .venv/bin/python calibration/calibrate_from_sword.py my_clip.mov --out calibration/myphone.json --sword sword_2
   ```
   It prints something like:
   `183 views, 1920x1080: rms 1.43 px, f 886.9, centre (956.3, 515.3), k1 +0.028 ..., FOV 94.5 x 62.7 deg`
4. **Is it good?**

   | check | good | if not |
   |---|---|---|
   | `rms` | under about 1.5 px | blur or bad frames: film slower, better light |
   | views | 50 or more | show two faces at once more often |
   | centre | near the image centre (±10%) | the cube never reached the edges: film the corners |
   | portrait vs landscape `f` | the same within a few % | one of the runs is unreliable |

5. **Use it:**
   ```bash
   .venv/bin/python -m shinai track --source "video:my_clip.mov" --calib calibration/myphone.json --show
   .venv/bin/python analysis/sword_analysis.py my_clip.mov --calib calibration/myphone.json   # cuts & guards
   ```

**What this gave for the iPhone 15 Pro footage of 2026-11-28:** portrait `f` = 926 px and landscape 887 px
(the same lens within 4%), field of view about 93° × 62°, nearly no distortion (the iPhone straightens video itself),
1.3–1.4 px rms. The sword line drawn from it lands exactly on the real shaft in the overlay videos.

---

## 5. Is this "hand-eye calibration"?

**Short answer: no, but its sibling (measuring the cubes) uses the same idea.**

**Hand-eye calibration** is the classic robotics problem: a camera is bolted to a robot hand (*eye-in-hand*) or
watches the robot (*eye-to-hand*). The **unknown fixed transform X** between the camera and the hand has to be
found. You move the robot to many poses. For each one you know the hand's motion **A** (from the robot's joints)
and the camera's motion **B** (from seeing a target). The fixed transform must satisfy **A X = X B** for every
pair of moves (Tsai–Lenz 1989, Park–Martin 1994; OpenCV `cv2.calibrateHandEye`).

How our steps compare:

| our step | what's unknown | is it hand-eye? |
|---|---|---|
| **camera calibration** with the cube (this guide) | the camera's lens (`f`, `cx`, `cy`, `k1`, `k2`) | **No.** Intrinsic calibration, like a checkerboard. Nothing is bolted to a robot |
| **measuring the cubes** (`solve_cube.py`) | the fixed pose of each plate on the cube | **Same family.** Several unknown *fixed* transforms between rigidly joined parts, found from many views |
| **base-to-tip length** (from frames with both cubes) | the fixed transform from base cube to tip cube | **Simpler than hand-eye.** Both cubes are seen in the *same* frame, so the transform is just base⁻¹·tip, averaged |
| **stereo extrinsics** (`stereo_refine.py`) | camera 2 relative to camera 1 | Related: a fixed transform between two rigid frames, both seeing the same target at once |

The key difference: in hand-eye, you **can't see both frames directly**, because you never see the hand's
coordinate frame in the image. So you only get *motions* (A and B) and must solve **A X = X B**. We can always see
every plate (or both cubes) **in the same image**, so we measure X directly, and refining it with a bundle adjustment
is more accurate than the A X = X B formulas.

**When we would need real hand-eye:** if you strapped the phone to your forearm, or to the shinai, and wanted the
fixed transform *phone → sword*. The phone would see the room, not the sword's tags. You'd then record the
sword's motion with the stereo camera (**A**) and the phone's own motion from the room (**B**), and solve
**A X = X B**. That's possible with `cv2.calibrateHandEye`, but not set up yet.

---

## 6. Common problems

| symptom | cause | fix |
|---|---|---|
| "only N views with 2+ plates" | the cube was seen face-on | turn it 45° so two faces show |
| rms over 2 px | motion blur, or a cube from the *other* sword | slow down, more light, check `--sword` |
| tracking works in the middle but fails at the edges | no calibration views near the edges | film the corners of the frame, then re-run |
| a different zoom or resolution later | intrinsics are only valid for one setting | calibrate each setting separately |
| distances 5–10% off | cube geometry measured with a different calibration | re-run `solve_cube.py` after recalibrating the stereo camera (section 3) |

---

## 7. Getting iPhone videos onto Linux (USB)

```bash
idevicepair pair                  # once: tap "Trust" on the phone
mkdir -p ~/iphone && ifuse ~/iphone
ls ~/iphone/DCIM/*APPLE/ | tail   # newest IMG_xxxx.MOV at the end
cp ~/iphone/DCIM/107APPLE/IMG_7606.MOV recordings/iphone_<date>/
fusermount -u ~/iphone
```

The videos are HEVC (H.265); OpenCV reads them and applies the portrait rotation automatically.
