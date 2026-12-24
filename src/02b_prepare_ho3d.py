"""HO-3D v3 'train' folder -> sequence folders. The public 'evaluation' split only gives the wrist, so we
split the TRAIN sequences instead: names ending in 14 (ABF14, GPMF14, ...) = test, the rest = train.
NOTE: the official WiLoR may have seen HO-3D train images, so tell your supervisor / write this in the report.
Example: python 02b_prepare_ho3d.py --root D:\\HO3D_v3 --max_frames 300
"""
# argparse: options; pickle: reads HO3D's .pkl annotation files.
import argparse, pickle
# Path: file paths.
from pathlib import Path
# numpy: arrays.
import numpy as np
# Project folder, HO3D order conversion, and the save function.
from common import PROJECT, ho3d_to_std, save_seq

# Command-line options.
ap = argparse.ArgumentParser()
# The HO3D download folder.
ap.add_argument("--root", required=True)
# Use only the first N frames (smaller data).
ap.add_argument("--max_frames", type=int, default=None, help="use only the first N frames of each sequence")
# Recordings whose name ends in this are test.
ap.add_argument("--test_suffix", default="14")
# Or use every recording for training.
ap.add_argument("--no_holdout", action="store_true", help="use ALL train sequences for training (when the official evaluation split is the test set)")
# Read the options.
a = ap.parse_args()
# HO3D's 'train' folder.
root = Path(a.root) / "train"
# For every recording:
for seq in sorted(p for p in root.iterdir() if p.is_dir()):
    # Sequences whose name ends in 14 are held out as test; the rest are training data.
    split = "test" if (seq.name.endswith(a.test_suffix) and not a.no_holdout) else "train"
    # Frame numbers of this recording.
    ids = sorted(p.stem for p in (seq / "rgb").iterdir())[: a.max_frames]
    # Frame paths, true 3D joints, true 2D joints.
    frames, g3, g2 = [], [], []
    # For every frame:
    for i in ids:
        # Image file type of this recording.
        ext = ".png" if (seq / "rgb" / (i + ".png")).exists() else ".jpg"
        # Load the frame's annotation.
        m = pickle.load(open(seq / "meta" / (i + ".pkl"), "rb"), encoding="latin1")
        # True 3D joints.
        j = m.get("handJoints3D")
        # Store the image path.
        frames.append(str(seq / "rgb" / (i + ext)))
        # Missing or broken annotation?
        if j is None or np.shape(j) != (21, 3) or not np.all(np.isfinite(j)):
            # Store NaN for this frame and move on.
            g3.append(np.full((21, 3), np.nan, np.float32)); g2.append(np.full((21, 2), np.nan, np.float32)); continue
        # Convert to our joint order and camera axes.
        j = ho3d_to_std(np.asarray(j, np.float32))
        # Project with the camera matrix to get the 2D joints ...
        uvw = (np.asarray(m["camMat"]) @ j.T).T
        # ... and store them (pixel = first two values / third value).
        g3.append(j); g2.append(uvw[:, :2] / uvw[:, 2:3])
    # Save the recording as one video folder (HO3D is always a right hand).
    save_seq(PROJECT / "data" / f"ho3d_{split}" / seq.name, frames, g3, g2, "right")
    # Show progress.
    print(split, seq.name, len(frames))
