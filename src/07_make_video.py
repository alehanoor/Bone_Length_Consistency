"""Side-by-side video: RGB frame | method 1 | method 2 ... with the chosen bone's length written on each skeleton.
  python 07_make_video.py --data ../data/dexycb_test --seq <name> --methods mediapipe option1 wilor"""
# argparse: options.
import argparse
# OpenCV (video) and numpy (arrays).
import cv2, numpy as np
# Project folder, bone list, bone lengths, frame reader.
from common import PROJECT, BONES, bone_lengths, read_frames_txt
# Command-line options.
ap = argparse.ArgumentParser()
# Test folder and video name.
ap.add_argument("--data", required=True); ap.add_argument("--seq", required=True)
# Methods to show and which bone.
ap.add_argument("--methods", nargs="+", default=["mediapipe", "option1"]); ap.add_argument("--bone", type=int, default=5)
# Read the options.
a = ap.parse_args()
# Predictions folder.
P = PROJECT / "results" / "preds"
# Folder of this video.
d = f"{a.data}/{a.seq}"
# True joints and frame paths.
gt = np.load(f"{d}/gt.npy"); frames = read_frames_txt(d)
# Every method's predictions.
preds = [np.load(P / m / f"{a.seq}.npy") for m in a.methods]
# Panel size in pixels, and one colour per method.
S, COLS = 360, [(255, 120, 0), (0, 160, 0), (0, 0, 220), (160, 0, 160), (0, 150, 150)]
# One panel: the skeleton seen from the front, centred on the wrist, with the bone length printed.
def panel(x, title, color, ref):
    # White square.
    img = np.full((S, S, 3), 255, np.uint8)
    # Method name at the top.
    cv2.putText(img, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    # Hand found?
    if not np.isnan(x).any():
        # Joints relative to the wrist.
        r = x - x[0]
        # Metres -> pixels (22 cm fits in 80% of the panel).
        pts = (S / 2 + r[:, :2] * (S * 0.8 / 0.22)).astype(int)
        # Shift down a little.
        pts[:, 1] += 40
        # For every bone:
        for p, c in BONES:
            # draw a line.
            cv2.line(img, tuple(pts[p]), tuple(pts[c]), color, 3)
        # For every joint:
        for q in pts:
            # draw a black dot.
            cv2.circle(img, tuple(q), 4, (0, 0, 0), -1)
        # Length of the chosen bone in mm.
        bl = np.linalg.norm(x[BONES[a.bone][1]] - x[BONES[a.bone][0]]) * 1000
        # Print it next to the true length.
        cv2.putText(img, f"bone {bl:5.1f} mm (true {ref:5.1f})", (8, S - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)
    # Return the panel.
    return img
# True bone length per frame.
true_len = 1000 * bone_lengths(gt)[:, a.bone]
# Video writer: 20 fps, all panels side by side.
vw = cv2.VideoWriter(str(PROJECT / "results" / "videos" / f"{a.seq}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20, (S * (len(preds) + 2), S))
# Each video frame becomes one row: image
# true hand
# one panel per method.
for t, f in enumerate(frames):
    # Camera image, resized to the panel size.
    rgb = cv2.resize(cv2.imread(f), (S, S))
    # Image + true hand + every method.
    row = [rgb, panel(gt[t], "ground truth", (0, 0, 0), true_len[t])] + [panel(p[t], m, COLS[i % 5], true_len[t]) for i, (m, p) in enumerate(zip(a.methods, preds))]
    # Write the row.
    vw.write(np.hstack(row))
# Finish the video file.
vw.release()
# Done.
print("saved results/videos/" + a.seq + ".mp4")
