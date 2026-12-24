"""FreiHAND still-image check: joint error and bone-length error per image (no time, so no jitter).
  python 05c_evaluate_stills.py --data ..\\data\\freihand_test --methods mediapipe wilor wilor_ft"""
# argparse: options; warnings: hide numpy warnings.
import argparse, warnings
# numpy and pandas.
import numpy as np, pandas as pd
# Helpers: folder list, bone lengths, wrist-relative joints, Procrustes.
from common import PROJECT, seq_dirs, bone_lengths, _root, _pa
# Hide warnings.
warnings.filterwarnings("ignore")
# Command-line options.
ap = argparse.ArgumentParser()
# Test folder and methods.
ap.add_argument("--data", required=True); ap.add_argument("--methods", nargs="+", required=True)
# Read the options.
a = ap.parse_args()
# Predictions folder.
P = PROJECT / "results" / "preds"
# FreiHAND is stored as one folder.
d = seq_dirs(a.data)[0]
# True joints.
gt = np.load(d / "gt.npy")
# Every method's predictions.
preds = {m: np.load(P / m / f"{d.name}.npy") for m in a.methods}
# Images with ground truth.
valid = ~np.isnan(gt).any((1, 2))
# Score only the images that every method found (the same images for all).
for p in preds.values():
    valid &= ~np.isnan(p).any((1, 2))                                   # SAME images for every method
# FreiHAND images are unrelated stills, so no bone variation or jitter here,
# only joint error and bone length error per image.
rows = {}
# For every method:
for m, p in preds.items():
    # How often it found the hand at all (percent).
    raw_found = 100 * (~np.isnan(p).any((1, 2)) & ~np.isnan(gt).any((1, 2))).sum() / (~np.isnan(gt).any((1, 2))).sum()
    # Wrist-relative joints on the shared images.
    pr, g = _root(p[valid]), _root(gt[valid])
    # Its scores:
    rows[m] = {
        # joint error (mm).
        "mpjpe_mm": 1000 * np.linalg.norm(pr - g, axis=-1)[:, 1:].mean(),
        # joint error after Procrustes alignment (mm).
        "pa_mpjpe_mm": 1000 * np.mean([np.linalg.norm(_pa(x, y) - y, axis=-1).mean() for x, y in zip(pr, g)]),
        # bone length error (mm).
        "bone_len_err_mm": 1000 * np.abs(bone_lengths(p[valid]) - bone_lengths(gt[valid])).mean(),
        # found rate.
        "detected_pct": raw_found,
    }
# As a table.
t = pd.DataFrame(rows).T.round(2)
# Header.
print(f"\nStill-image check on {valid.sum()} FreiHAND images that every method found:\n")
# Print it.
print(t.to_string())
# Save it.
t.to_csv(PROJECT / "results" / "tables" / "freihand_stills.csv")
