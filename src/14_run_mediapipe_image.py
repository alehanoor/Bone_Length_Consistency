"""Option 1 (analytic kinematic algorithm), step 0: MediaPipe IMAGE landmarks for every test video.

The algorithm starts from MediaPipe's normalised image landmarks (x, y in [0, 1], z relative to the wrist)
plus the hand label, not from the hand-centred 'world' landmarks that 03_run_mediapipe.py saves.
Same MediaPipe model and settings as 03_run_mediapipe.py (VIDEO mode, one hand, 30 fps timestamps).

  python 14_run_mediapipe_image.py --data ..\\datasets\\bone_test\\dexycb_test
  python 14_run_mediapipe_image.py --data ..\\datasets\\bone_test\\ho3d_test
-> results/preds/_mp_image/<video>.npz  with  lm (T,21,3) NaN = no hand,  hand (T,) 'left'/'right'/'',  size (W,H)
"""
# argparse: read the command-line options.
import argparse
# OpenCV (images) and numpy (arrays).
import cv2, numpy as np
# tqdm: progress bar.
from tqdm import tqdm
# Project folder and helpers to find the test videos and their frames.
from common import PROJECT, seq_dirs, read_frames_txt
# The MediaPipe wrapper from hand3d.
from hand3d.detector import HandDetector

# Command-line options.
ap = argparse.ArgumentParser()
# The folder of test videos.
ap.add_argument("--data", required=True)
# The MediaPipe model file.
ap.add_argument("--model", default=str(PROJECT / "models" / "hand_landmarker.task"))
# Frame rate used for the timestamps.
ap.add_argument("--fps", type=float, default=30)
# Read the options.
a = ap.parse_args()

# Output folder.
dest = PROJECT / "results" / "preds" / "_mp_image"
# Create it if needed.
dest.mkdir(parents=True, exist_ok=True)
# For every test video (with a progress bar):
for d in tqdm(seq_dirs(a.data)):
    # Output file of this video.
    out = dest / f"{d.name}.npz"
    # Already done?
    if out.exists():
        # Skip it.
        continue
    # Paths of the video's frames.
    frames = read_frames_txt(d)
    # A fresh detector per video (one hand, not mirrored, video mode).
    det = HandDetector(max_hands=1, mirrored_input=False, video=True, model_path=a.model)
    # Landmarks for every frame, NaN until a hand is found.
    lm = np.full((len(frames), 21, 3), np.nan, np.float32)
    # Hand label for every frame ('left' / 'right' / '').
    hand = np.array([""] * len(frames), dtype="<U5")
    # Image size (filled in below).
    size = None
    # For every frame:
    for i, f in enumerate(frames):
        # Read the image (OpenCV gives BGR colour order).
        bgr = cv2.imread(f)
        # Remember its width and height.
        size = (bgr.shape[1], bgr.shape[0])
        # Convert to RGB and run MediaPipe with this frame's timestamp in ms.
        hits = det(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), int(1000 * i / a.fps))
        # Hand found?
        if hits:
            # Keep the most confident hand.
            label, score, l = max(hits, key=lambda h: h[1])
            # Store its landmarks and label.
            lm[i], hand[i] = l, label
    # Close the detector.
    det.close()
    # Save landmarks, labels and image size together in one .npz file.
    np.savez(out, lm=lm, hand=hand, size=np.array(size))
# Done.
print("saved to", dest)
