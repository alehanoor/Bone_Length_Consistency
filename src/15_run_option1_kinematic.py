"""Option 1 = analytic kinematic algorithm (Aleha's part), run on the same test videos as every other method.
The algorithm itself is in src/hand3d.

Per frame, causal (works live, frame by frame):
  1. wrist depth Z_w  (a depth camera reading at the wrist pixel, then Z_w <- 0.8 Z_w + 0.2 Z_new)
  2. lift MediaPipe image landmarks to camera space:  s = L_ref / |m0 - m9|,  Z_i = Z_w + s z_i,  pinhole back-projection
  3. adaptive low-pass  alpha = clip(0.3 + 1.5 |delta|, 0.1, 0.8)  +  constant-velocity Kalman filter (setting 1)
  4. analytic bone-length fitting: from the wrist outward, keep each bone's direction, set its length
     to the T-pose template length

Result sets written to results/preds/<name>/<video>.npy (metres, NaN = no hand):
  mediapipe_cam       step 2 only: MediaPipe image landmarks lifted to camera space (no filter, no fitting)  [ablation]
  option1_kin         the algorithm: steps 1-4, template lengths, L_ref = 85 mm
  option1_kin_k2      same, with Kalman setting 2 (Q 0.01, R 1) instead of setting 1 (Q 0.1/0.01, R 10)     [ablation]
  option1_kin_hand    + the person's measured hand size (template scaled to their wrist-to-middle-knuckle length)
                      + joint-angle limits (PIP -15..110 deg, DIP -25..90 deg)                       [ablation]
  option1_kin_webcam  the algorithm with NO depth sensor: Z_w from hand size in pixels (Z = f L_ref / l_px)

Depth: the test sets contain no depth maps, so the true wrist depth from the ground truth stands in for the
depth-camera reading (an ideal depth sensor). option1_kin_webcam uses no ground-truth depth at all.
Camera intrinsics: DexYCB from its own 2D/3D annotations (exact); HO3D from MediaPipe's 2D joints vs the 3D
ground truth (least squares, fx = fy), because the HO3D camera files are not in this folder.

  python 15_run_option1_kinematic.py --data ..\\datasets\\bone_test\\dexycb_test
  python 15_run_option1_kinematic.py --data ..\\datasets\\bone_test\\ho3d_test
"""
# argparse: command-line options; json: save each video's camera calibration.
import argparse, json
# numpy: arrays.
import numpy as np
# tqdm: progress bar.
from tqdm import tqdm
# Project folder and the helper that lists the test videos.
from common import PROJECT, seq_dirs
# Camera model.
from hand3d.camera import Intrinsics
# Webcam depth source (wrist depth from the hand's size).
from hand3d.depth_sources import GeometryDepth
# The Option 1 tracker and its settings.
from hand3d.pipeline import HandTracker, TrackerConfig

# Command-line options.
ap = argparse.ArgumentParser()
# Folder of test videos (DexYCB or HO3D).
ap.add_argument("--data", required=True)
# Frame rate, used to give each frame its time.
ap.add_argument("--fps", type=float, default=30)
# Reference wrist-to-knuckle length.
ap.add_argument("--ref_mm", type=float, default=85.0, help="reference wrist-to-middle-knuckle length (mm)")
# Read the options.
a = ap.parse_args()
# Folder where every method saves its predictions.
P = PROJECT / "results" / "preds"
# Folder for the camera calibrations (created if missing).
CAL = PROJECT / "results" / "calibration"; CAL.mkdir(parents=True, exist_ok=True)
# The five result sets this script writes.
NAMES = ["mediapipe_cam", "option1_kin", "option1_kin_k2", "option1_kin_hand", "option1_kin_webcam"]
# For each of them:
for n in NAMES:
    # create its output folder.
    (P / n).mkdir(parents=True, exist_ok=True)


# Camera calibration from the data: we know the true 3D joints and where they appear in the image.
def fit_intrinsics(X, uv, W, H, same_f=False):
    """Least squares u = fx X/Z + cx, v = fy Y/Z + cy (X metres, uv pixels), with outlier trimming."""
    # Keep points that are real numbers and in front of the camera (Z > 0).
    ok = np.isfinite(X).all(1) & np.isfinite(uv).all(1) & (X[:, 2] > 0)
    # Drop the others.
    X, uv = X[ok], uv[ok]
    # X/Z and Y/Z of every point.
    a_, b_ = X[:, 0] / X[:, 2], X[:, 1] / X[:, 2]
    # Start with every point kept.
    keep = np.ones(len(X), bool)
    # Repeat 5 times (each round drops the outliers of the previous one).
    for _ in range(5):
        # Same focal length for x and y (used for HO3D)?
        if same_f:
            # Build the equations u = f X/Z + cx and v = f Y/Z + cy as one matrix (unknowns: f, cx, cy).
            A = np.zeros((2 * keep.sum(), 3)); A[0::2, 0], A[0::2, 1] = a_[keep], 1; A[1::2, 0], A[1::2, 2] = b_[keep], 1
            # The measured pixel values u, v interleaved.
            y = np.empty(2 * keep.sum()); y[0::2], y[1::2] = uv[keep, 0], uv[keep, 1]
            # Solve by least squares.
            f, cx, cy = np.linalg.lstsq(A, y, rcond=None)[0]; fx = fy = f
        # Separate focal lengths (used for DexYCB):
        else:
            # solve u = fx X/Z + cx.
            fx, cx = np.linalg.lstsq(np.c_[a_[keep], np.ones(keep.sum())], uv[keep, 0], rcond=None)[0]
            # solve v = fy Y/Z + cy.
            fy, cy = np.linalg.lstsq(np.c_[b_[keep], np.ones(keep.sum())], uv[keep, 1], rcond=None)[0]
        # Error of every point in pixels with this camera.
        r = np.hypot(fx * a_ + cx - uv[:, 0], fy * b_ + cy - uv[:, 1])
        # Keep points with an error below 3 x the median error (drops outliers).
        keep = r < max(3 * np.median(r[keep]), 1.0)
    # Return the camera and its median error in pixels.
    return Intrinsics(float(fx), float(fy), float(cx), float(cy), int(W), int(H)), float(np.median(r[keep]))


# The test sets have no depth maps, so the TRUE wrist depth plays the role of a perfect depth camera.
# Only the wrist depth comes from here; every joint still comes from MediaPipe.
class IdealSensor:
    """Stands in for the depth camera: returns the true wrist depth (mm) of the current frame."""
    # Same name as a real depth camera, so the tracker treats it as one.
    name = "A_sensor"
    # The depth of the current frame (set in the frame loop below).
    z = None
    # Called by the tracker every frame:
    def __call__(self, *_, **__):
        # return the current true wrist depth.
        return self.z


# Find the camera of one video.
def calibrate(d):
    # True 3D joints.
    gt = np.load(d / "gt.npy").astype(np.float64)
    # Saved MediaPipe results of this video.
    mp = np.load(P / "_mp_image" / f"{d.name}.npz")
    # Image width and height.
    W, H = mp["size"]
    # True 2D joints.
    gt2d = np.load(d / "gt2d.npy")
    # Dataset has 2D annotations (DexYCB)?
    if np.isfinite(gt2d).any():
        # Exact calibration from true 2D vs true 3D.
        intr, res = fit_intrinsics(gt.reshape(-1, 3), gt2d.reshape(-1, 2), W, H)
        # Return it with a note on how it was found.
        return intr, res, "from the dataset's 2D/3D annotations"
    # HO3D: no 2D annotations, so use MediaPipe's 2D joints (fractions -> pixels).
    uv = mp["lm"][..., :2].astype(np.float64) * np.array([W, H])
    # Calibrate from MediaPipe 2D vs true 3D, one focal length.
    intr, res = fit_intrinsics(gt.reshape(-1, 3), uv.reshape(-1, 2), W, H, same_f=True)
    # Return it with a note on how it was found.
    return intr, res, "from MediaPipe 2D joints vs 3D ground truth"


# All test videos.
dirs = seq_dirs(a.data)
# Calibrate every video.
cal = {d.name: calibrate(d) for d in dirs}
# Median focal length over the dataset.
f_med = np.median([c[0].fx for c in cal.values()])
# Median image centre over the dataset.
cx_med, cy_med = np.median([c[0].cx for c in cal.values()]), np.median([c[0].cy for c in cal.values()])
# For every video:
for n, (intr, res, how) in cal.items():                  # implausible fit (e.g. MediaPipe found the hand in few frames)
    # Focal length far from the median (e.g. too few frames with a hand)?
    if not (0.8 * f_med < intr.fx < 1.25 * f_med):
        # Then use the dataset's median camera instead.
        cal[n] = (Intrinsics(f_med, f_med, cx_med, cy_med, intr.width, intr.height), res,
                  f"fit failed (fx {intr.fx:.0f}); median of the other videos of this dataset used")

# Main loop over the test videos (with a progress bar):
for d in tqdm(dirs):
    gt = np.load(d / "gt.npy").astype(np.float64)                     # (T,21,3) metres
    # Saved MediaPipe results.
    mp = np.load(P / "_mp_image" / f"{d.name}.npz")
    # Landmarks and hand labels per frame.
    lm, hand = mp["lm"].astype(np.float64), mp["hand"]
    # Number of frames.
    T = len(gt)
    # This video's camera.
    intr, res, how = cal[d.name]
    # Save the camera to results/calibration/<video>.json.
    json.dump(dict(fx=intr.fx, fy=intr.fy, cx=intr.cx, cy=intr.cy, width=intr.width, height=intr.height,
                   residual_px=res, source=how), open(CAL / f"{d.name}.json", "w"), indent=2)
    # ---- the person's hand size (measured once, like a ruler): wrist -> middle knuckle
    # Hand size, measured once (like a ruler): median wrist -> middle-knuckle distance, in mm.
    hand_mm = float(np.nanmedian(np.linalg.norm(gt[:, 9] - gt[:, 0], axis=-1)) * 1000)
    # The perfect depth camera.
    sensor = IdealSensor()
    # Settings shared by the runs: 85 mm reference, template bone lengths, no angle limits.
    base = dict(ref_mm=a.ref_mm, personal_lengths="template", angle_limits=False)
    runs = {                                                       # name -> (tracker, which stage to keep)
        # Main result: Kalman setting 1, keep R2 (fitted).
        "option1_kin": (HandTracker(intr, sensor, TrackerConfig(**base, kalman="k1")), "fitted"),
        # Ablation: Kalman setting 2.
        "option1_kin_k2": (HandTracker(intr, sensor, TrackerConfig(**base, kalman="k2")), "fitted"),
        # Ablation: the person's hand size + angle limits, keep R3 (improved).
        "option1_kin_hand": (HandTracker(intr, sensor, TrackerConfig(ref_mm=hand_mm, personal_lengths="ruler", angle_limits=True)), "improved"),
        # Webcam version: depth from hand size instead of a sensor.
        "option1_kin_webcam": (HandTracker(intr, GeometryDepth(ref_mm=a.ref_mm), TrackerConfig(**base, kalman="k1")), "fitted"),
    }
    # Output arrays, NaN until a hand is found.
    out = {n: np.full((T, 21, 3), np.nan) for n in NAMES}
    # Frame by frame, in time order, exactly as it would run live:
    for t in range(T):
        # Hand found in this frame?
        found = np.isfinite(lm[t]).all() and hand[t] != ""
        # Give the 'sensor' this frame's true wrist depth (metres -> mm).
        sensor.z = float(gt[t, 0, 2] * 1000) if np.isfinite(gt[t, 0, 2]) else None
        # The saved MediaPipe detection in the format the tracker expects.
        dets = [(str(hand[t]), 1.0, lm[t])] if found else []
        # Run every version on this frame.
        for name, (tr, stage) in runs.items():
            # The tracker is given the saved detection, so MediaPipe is not run again.
            r = tr.process(None, t=t / a.fps, detections=dets)
            # Hand found?
            if found:
                # Result for this hand.
                h = r[str(hand[t])]
                # Keep the chosen stage, mm -> metres (like every other method).
                out[name][t] = getattr(h, stage) / 1000
                # From the main run only:
                if name == "option1_kin":
                    # also keep R0 = MediaPipe lifted to 3D, no filter, no fitting.
                    out["mediapipe_cam"][t] = h.raw / 1000
    # For every result set:
    for n in NAMES:
        # save this video's predictions.
        np.save(P / n / f"{d.name}.npy", out[n].astype(np.float32))
# Done.
print("saved", ", ".join(NAMES), "in", P)
