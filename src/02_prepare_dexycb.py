"""Turn the DexYCB download into small 'sequence folders' (frames.txt, gt.npy, gt2d.npy, side.txt).
Test  = official s0 test:  subjects 3-10, every 5th sequence (index 4,9,...).
Train = official s0 train: all subjects, the other sequences.
Example:  python 02_prepare_dexycb.py --root D:\\dex-ycb --split test --subjects 2 3 --cams 1
"""
# argparse: options; os: file system.
import argparse, os
# Path: file paths.
from pathlib import Path
# numpy: arrays; yaml: reads DexYCB's meta.yml files.
import numpy as np, yaml
# Project folder and the function that saves one video folder.
from common import PROJECT, save_seq

# Command-line options.
ap = argparse.ArgumentParser()
# The DexYCB download folder.
ap.add_argument("--root", required=True, help="folder that contains 20200709-subject-01 ... calibration")
# Make the test set or the training set.
ap.add_argument("--split", choices=["test", "train"], required=True)
# Which subjects to use.
ap.add_argument("--subjects", type=int, nargs="*", help="subject NUMBERS you downloaded, e.g. 3 4 (default: every subject folder found)")
# How many camera views per recording.
ap.add_argument("--cams", type=int, default=1, help="how many camera views per sequence")
# Limit for quick tests.
ap.add_argument("--max_seqs", type=int, default=None, help="max sequences per subject (quick tests)")
# Output folder (default data/dexycb_<split>).
ap.add_argument("--out", default=None)
# Read the options.
a = ap.parse_args()

# re: regular expressions, to find folder names like '...-subject-03'.
import re
# Download folder.
root = Path(a.root)
found = {}                                                     # subject number -> folder (looks 2 levels deep, in case of nested unzip)
# Look in the folder and one level below it (in case the zip was unpacked into a sub-folder).
for d in [root] + [p for p in root.iterdir() if p.is_dir()]:
    # And one more level.
    for p in [d] + [q for q in d.iterdir() if q.is_dir()]:
        # Folder name ends in 'subject-NN'?
        m = re.search(r"subject-(\d\d)$", p.name)
        # And it really contains recordings?
        if m and any(c.is_dir() for c in p.iterdir()):
            # Remember it under its subject number.
            found[int(m.group(1))] = p
# Show what was found.
print("subject folders found:", {k: str(v) for k, v in sorted(found.items())})
# Nothing found?
if not found:
    # Stop with a helpful message.
    raise SystemExit(f"No folder named like '20200820-subject-03' inside {root}. Run  dir \"{root}\"  and send me the result.")
# Subjects to use: the ones asked for, or all found.
want = a.subjects if a.subjects else sorted(found)
# Asked-for subjects that are not there.
missing = [n for n in want if n not in found]
# Any?
if missing:
    # Stop with a helpful message.
    raise SystemExit(f"Subject(s) {missing} are not in {root}. You have: {sorted(found)}. Use --subjects {' '.join(map(str, sorted(found)))}")
# Output folder.
out = Path(a.out) if a.out else PROJECT / "data" / f"dexycb_{a.split}"
# Counter of saved videos.
n_saved = 0
# For every subject:
for si in want:
    # Its folder.
    sdir = found[si]
    # Its recordings, sorted.
    seqs = sorted(p for p in sdir.iterdir() if p.is_dir())
    # Official DexYCB split: every 5th recording is test, the others are training data.
    pick = [s for i, s in enumerate(seqs) if (i % 5 == 4) == (a.split == "test")]
    # For every chosen recording:
    for seq in pick[: a.max_seqs]:
        # Left or right hand (from meta.yml).
        side = yaml.safe_load(open(seq / "meta.yml"))["mano_sides"][0]
        # The camera views to use.
        cams = sorted(p for p in seq.iterdir() if p.is_dir())[: a.cams]
        # For every camera view:
        for cam in cams:
            # One label file per frame.
            labels = sorted(cam.glob("labels_*.npz"))
            # Frame paths, true 3D joints, true 2D joints.
            frames, g3, g2 = [], [], []
            # For every frame:
            for lf in labels:
                # Load its labels.
                z = np.load(lf)
                # True 3D joints (metres) and 2D joints (pixels).
                j3, j2 = z["joint_3d"][0].astype(np.float32), z["joint_2d"][0].astype(np.float32)
                # Frames without a valid annotation are filled with -1 or 0.
                bad = np.all(j3 == -1) or np.all(j3 == 0) or np.all(j2 == -1)
                # Such a frame?
                if bad:
                    # Store it as NaN (it is skipped when scoring).
                    j3[:], j2[:] = np.nan, np.nan
                # The colour image that belongs to this label file.
                frames.append(str(cam / lf.name.replace("labels_", "color_").replace(".npz", ".jpg")))
                # Store the joints.
                g3.append(j3); g2.append(j2)
            # Save this view as one video folder.
            save_seq(out / f"subject-{si:02d}__{seq.name}__{cam.name}", frames, g3, g2, side)
            # Count it.
            n_saved += 1
# Done.
print(f"saved {n_saved} sequences to {out}")
