"""HO-3D OFFICIAL evaluation split (test).  Needs 2 things:
   --root : the HO-3D v3 folder (contains  evaluation/  and  evaluation.txt)
   --gt   : the folder you download from the 'GT download link (HO-3D v3)' on the HO-3D GitHub page.
            It must contain  evaluation_xyz.json
Example: python 02d_prepare_ho3d_eval.py --root D:\\HO3D_v3 --gt D:\\HO3D_v3_gt --max_frames 300"""
# argparse: options; json: the ground-truth file.
import argparse, json
# defaultdict: a dictionary that creates an empty list for a new key.
from collections import defaultdict
# Path: file paths.
from pathlib import Path
# numpy: arrays.
import numpy as np
# Project folder, HO3D conversion, bone lengths (for the check) and the save function.
from common import PROJECT, ho3d_to_std, bone_lengths, save_seq

# Command-line options.
ap = argparse.ArgumentParser()
# HO3D folder and ground-truth folder.
ap.add_argument("--root", required=True); ap.add_argument("--gt", required=True)
# Use only the first N frames per video.
ap.add_argument("--max_frames", type=int, default=None, help="first N frames of each sequence")
# Read the options.
a = ap.parse_args()
# The two folders.
root, gtdir = Path(a.root), Path(a.gt)
# The list of evaluation frames, e.g. 'AP10/0000'.
names = [l.strip() for l in open(root / "evaluation.txt") if l.strip()]            # lines like  AP10/0000
# True 3D joints of all those frames.
xyz = np.array(json.load(open(gtdir / "evaluation_xyz.json")), np.float32)
# Show the counts.
print("frames listed:", len(names), "| ground-truth entries:", xyz.shape)
# Both lists must have the same length.
assert xyz.shape == (len(names), 21, 3), "ground truth and evaluation.txt do not match - send me this message"

# Group the listed frames by video (AP10, AP11, ...).
seqs = defaultdict(list)
# For every listed frame:
for n, line in enumerate(names):
    # Video name and frame number.
    s, i = line.split("/")
    # Add (frame number, position in the list) to its video.
    seqs[s].append((i, n))
# For every video:
for s, items in sorted(seqs.items()):
    # Frames in order (limited if asked).
    items = sorted(items)[: a.max_frames]
    # Frame paths and true 3D joints.
    frames, g3 = [], []
    # For every frame:
    for i, n in items:
        # Image file type.
        ext = ".png" if (root / "evaluation" / s / "rgb" / (i + ".png")).exists() else ".jpg"
        # Image path.
        frames.append(str(root / "evaluation" / s / "rgb" / (i + ext)))
        # Its true joints in our order and axes.
        g3.append(ho3d_to_std(xyz[n]))
    # As one array.
    g3 = np.array(g3, np.float32)
    # Save the video (no 2D ground truth here, so NaN).
    save_seq(PROJECT / "data" / "ho3d_test" / s, frames, g3, np.full((len(g3), 21, 2), np.nan), "right")
    # Show progress.
    print(s, len(frames), "frames")

# sanity check: a real hand has finger bones of roughly 1.5 to 7 cm and sits in FRONT of the camera (z > 0)
# First frame of every video.
chk = np.array([np.load(PROJECT / "data" / "ho3d_test" / s / "gt.npy")[0] for s in seqs])
# Median bone length in mm.
bl = np.median(bone_lengths(chk)) * 1000
# Print the check.
print(f"sanity: median bone {bl:.0f} mm (expect about 25-45), hand depth z > 0: {bool((chk[:, :, 2] > 0).all())}")
# Stop if the units or the axes look wrong.
assert 10 < bl < 80 and (chk[:, :, 2] > 0).all(), "numbers look wrong (units or axes) - send me this output"
