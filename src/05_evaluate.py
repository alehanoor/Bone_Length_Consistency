"""Compare methods on the same frames and write the results table.
  python 05_evaluate.py --data ../data/dexycb_test --methods mediapipe option1 wilor wilor_medbeta wilor_ft"""
# argparse: options; warnings: to hide numpy's empty-slice warnings.
import argparse, warnings
# numpy (arrays) and pandas (tables).
import numpy as np, pandas as pd
# Project folder, the list of test videos, and the scoring function.
from common import PROJECT, seq_dirs, evaluate
# Hide warnings in the output.
warnings.filterwarnings("ignore")
# Command-line options.
ap = argparse.ArgumentParser()
# Folder of test videos.
ap.add_argument("--data", required=True)
# Methods to compare.
ap.add_argument("--methods", nargs="+", default=["mediapipe", "option1"])
# Name for the output tables.
ap.add_argument("--tag", default=None)
# Read the options.
a = ap.parse_args()
# Folder with every method's predictions.
P = PROJECT / "results" / "preds"
# One row per (method, video).
rows = []
# For every test video: load the true joints and every method's predictions.
for d in seq_dirs(a.data):
    # True joints.
    gt = np.load(d / "gt.npy")
    # Predictions of each method that has this video.
    preds = {m: np.load(P / m / f"{d.name}.npy") for m in a.methods if (P / m / f"{d.name}.npy").exists()}
    # Some method missing this video?
    if len(preds) < len(a.methods):
        continue                                                     # skip sequences not run by every method
    # Start with the frames that have ground truth.
    valid = ~np.isnan(gt).any((1, 2))
    # Fair comparison: score only the frames where EVERY method found the hand
    # (otherwise a method could look better just by skipping the hard frames).
    for p in preds.values():
        valid &= ~np.isnan(p).any((1, 2))                            # SAME frames for every method
    # Fewer than 10 shared frames?
    if valid.sum() < 10:
        # Skip the video.
        continue
    # For every method:
    for m, p in preds.items():
        # Score it on the shared frames only.
        r = evaluate(np.where(valid[:, None, None], p, np.nan), np.where(valid[:, None, None], gt, np.nan))
        # detected_pct uses all frames: how often this method found the hand at all.
        r.update(method=m, seq=d.name, detected_pct=100 * (~np.isnan(p).any((1, 2)) & ~np.isnan(gt).any((1, 2))).sum() / max(1, (~np.isnan(gt).any((1, 2))).sum()))
        # Add the row.
        rows.append(r)
# All rows as a table.
df = pd.DataFrame(rows)
# The columns of the report tables.
cols = ["bone_std_mm", "bone_len_err_mm", "mpjpe_mm", "pa_mpjpe_mm", "accel_err_mm", "detected_pct"]
# Average over the videos (each video counts equally) = the tables in the report.
table = df.groupby("method")[cols].mean().reindex(a.methods).round(2)
# Print how many videos.
print(f"\n{df.seq.nunique()} sequences, same frames for every method:\n")
# Print the table.
print(table.to_string())
# Table name: --tag, or the folder name.
tag = a.tag or a.data.rstrip("/\\").split("/")[-1].split("\\")[-1]
# Save the per-video scores.
df.to_csv(PROJECT / "results" / "tables" / f"{tag}_per_sequence.csv", index=False)
# Save the summary.
table.to_csv(PROJECT / "results" / "tables" / f"{tag}_summary.csv")
# Save it as a Markdown table too.
(PROJECT / "results" / "tables" / f"{tag}_summary.md").write_text(table.to_markdown())
# Done.
print("\nSaved in results/tables/")
