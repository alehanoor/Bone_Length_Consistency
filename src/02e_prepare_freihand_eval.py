"""FreiHAND evaluation set (3,960 single images) -> test folder for the STILL-IMAGE check.
Needs FreiHAND_pub_v2_eval.zip (724 MB, 'evaluation set with annotations') unzipped; it must contain
evaluation/rgb/, evaluation_xyz.json and evaluation_K.json.
Example: python 02e_prepare_freihand_eval.py --root C:\\datasets\\FreiHAND_pub_v2_eval"""
# argparse: options; json: annotation files.
import argparse, json
# Path: file paths.
from pathlib import Path
# numpy: arrays.
import numpy as np
# Project folder, bone lengths (for the check) and the save function.
from common import PROJECT, bone_lengths, save_seq

# Command-line options.
ap = argparse.ArgumentParser()
# FreiHAND evaluation folder.
ap.add_argument("--root", required=True)
# Use only the first N images.
ap.add_argument("--n", type=int, default=None, help="use only the first N images (quick test)")
# Read the options.
a = ap.parse_args()
# Folder.
root = Path(a.root)
# True 3D joints.
xyz = np.array(json.load(open(root / "evaluation_xyz.json")), np.float32)
# Camera matrix of every image.
K = np.array(json.load(open(root / "evaluation_K.json")), np.float32)
# Number of images to use.
n = len(xyz) if a.n is None else min(a.n, len(xyz))
# Show the count.
print("annotations:", xyz.shape, "(expected 3960 x 21 x 3)")
# Image paths.
frames = [str(root / "evaluation" / "rgb" / f"{i:08d}.jpg") for i in range(n)]
# Stop if the images are not there.
assert Path(frames[0]).exists(), f"cannot find {frames[0]}"
# Project the 3D joints with each image's camera matrix K to get the 2D joints.
uvw = np.einsum("nij,nkj->nki", K[:n], xyz[:n])
# Output folder.
d = PROJECT / "data" / "freihand_test" / "all"
# Save (pixel = first two values / third value).
save_seq(d, frames, xyz[:n], uvw[..., :2] / uvw[..., 2:3], "right")
# Mark it as single images.
(d / "single.flag").write_text("single images, no time")
# Median bone length in mm.
bl = np.median(bone_lengths(xyz[:n])) * 1000
# Print the check.
print(f"saved {n} images to {d} | sanity: median bone {bl:.0f} mm (expect about 25-45)")
# Stop if the numbers look wrong.
assert 10 < bl < 80, "numbers look wrong - send me this output"
