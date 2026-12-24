"""Graphs for the report.
  python 06_make_plots.py --data ../data/dexycb_test --seq <sequence folder name> --methods mediapipe option1 wilor"""
# argparse: options.
import argparse
# Matplotlib without a window.
import matplotlib; matplotlib.use("Agg")
# Plotting.
import matplotlib.pyplot as plt
# numpy and pandas.
import numpy as np, pandas as pd
# Project folder, bone lengths and bone names.
from common import PROJECT, bone_lengths, BONE_NAMES
# Command-line options.
ap = argparse.ArgumentParser()
# Test folder and the video to plot.
ap.add_argument("--data", required=True); ap.add_argument("--seq", required=True)
# Methods and which bone (5 = index finger, knuckle to middle joint).
ap.add_argument("--methods", nargs="+", default=["mediapipe", "option1"]); ap.add_argument("--bone", type=int, default=5)
# Read the options.
a = ap.parse_args()
# Predictions and graphs folders.
P, G = PROJECT / "results" / "preds", PROJECT / "results" / "graphs"
# True joints of the video.
gt = np.load(f"{a.data}/{a.seq}/gt.npy")
# New figure.
plt.figure(figsize=(9, 4))
# Line plot: one bone's length over time, with the true length dashed.
plt.plot(1000 * bone_lengths(gt)[:, a.bone], "k--", label="ground truth")
# For every method:
for m in a.methods:
    # its bone length over time.
    plt.plot(1000 * bone_lengths(np.load(P / m / f"{a.seq}.npy"))[:, a.bone], label=m)
# Labels, title, legend.
plt.xlabel("frame"); plt.ylabel("bone length (mm)"); plt.title(f"Bone '{BONE_NAMES[a.bone]}' over time"); plt.legend(); plt.tight_layout()
# Save.
plt.savefig(G / f"bone_over_time_{a.seq}.png", dpi=200); plt.close()
# Table name = folder name.
tag = a.data.rstrip("/\\").replace("\\", "/").split("/")[-1]
# Bar chart from the summary table written by 05_evaluate.py.
try:
    # Read the summary.
    t = pd.read_csv(PROJECT / "results" / "tables" / f"{tag}_summary.csv", index_col=0)
    # Three charts side by side.
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.5))
    # Bone variation, joint error, jitter:
    for k, c in zip(["bone_std_mm", "mpjpe_mm", "accel_err_mm"], ax):
        # one bar per method.
        t[k].plot.bar(ax=c, color="#4c72b0"); c.set_title(k); c.set_xlabel("")
    # Save.
    plt.tight_layout(); plt.savefig(G / f"bars_{tag}.png", dpi=200)
# Summary missing?
except FileNotFoundError:
    # Say what to run first.
    print("run 05_evaluate.py first for the bar chart")
# Done.
print("saved graphs in results/graphs")
