"""FreiHAND (training/ folder, single images) -> one folder used for TRAINING only.
Example: python 02c_prepare_freihand.py --root D:\\FreiHAND_pub_v2 --n 8000"""
# argparse: options; json: FreiHAND's annotation files.
import argparse, json
# Path: file paths.
from pathlib import Path
# numpy: arrays.
import numpy as np
# Project folder and the save function.
from common import PROJECT, save_seq

# Command-line options.
ap = argparse.ArgumentParser()
# The FreiHAND download folder.
ap.add_argument("--root", required=True)
# How many images to use.
ap.add_argument("--n", type=int, default=8000)
# Read the options.
a = ap.parse_args()
# Download folder.
root = Path(a.root)
# True 3D joints of every image.
xyz = np.array(json.load(open(root / "training_xyz.json")), np.float32)
# Camera matrix K of every image.
K = np.array(json.load(open(root / "training_K.json")), np.float32)
n = min(a.n, 32560)                       # first 32560 = one version of each unique sample
# Fixed random generator (seed 0), so the training set is the same on every run.
rng = np.random.default_rng(0)
# Pick n different images at random.
ids = np.sort(rng.choice(32560, n, replace=False))
# Their file paths.
frames = [str(root / "training" / "rgb" / f"{i:08d}.jpg") for i in ids]
# Their 3D joints.
g3 = xyz[ids]
# Project the 3D joints with each image's camera matrix K ...
uvw = np.einsum("nij,nkj->nki", K[ids], g3)
# ... to get the 2D joints in pixels.
g2 = uvw[..., :2] / uvw[..., 2:3]
# Output folder.
d = PROJECT / "data" / "freihand_train" / "all"
# Save everything as one folder.
save_seq(d, frames, g3, g2, "right")
# Mark it as single images (no time order, so no video losses).
(d / "single.flag").write_text("single images, no time")
# Done.
print("saved", n, "images to", d)
