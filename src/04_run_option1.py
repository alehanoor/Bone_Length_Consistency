"""Option 1: fixed bone lengths + angle limits + smoothing, applied to the MediaPipe results.
  python 04_run_option1.py                      -> results/preds/option1
  python 04_run_option1.py --win 1 --name option1_nosmooth     (ablation: no smoothing)
  python 04_run_option1.py --max_bend 0 --name option1_noangle (ablation: no angle limit)"""
# argparse: options.
import argparse
# numpy: arrays.
import numpy as np
# Project folder and the earlier Option 1 function.
from common import PROJECT, option1
# Command-line options.
ap = argparse.ArgumentParser()
# Input result set (MediaPipe) and output name.
ap.add_argument("--src", default="mediapipe"); ap.add_argument("--name", default="option1")
# Smoothing window and bend limit.
ap.add_argument("--win", type=int, default=5); ap.add_argument("--max_bend", type=float, default=110)
# Which order of steps.
ap.add_argument("--order", default="proposal", choices=["proposal", "smooth_first"])
# Read the options.
a = ap.parse_args()
# Note: this is the EARLIER Option 1 (median lengths, offline), saved as 'option1'.
# It is the 'median fix' row of the ablation. The final Option 1 is 15_run_option1_kinematic.py.
src, dst = PROJECT / "results" / "preds" / a.src, PROJECT / "results" / "preds" / a.name
# Create the output folder.
dst.mkdir(parents=True, exist_ok=True)
# For every video's MediaPipe result:
for f in sorted(src.glob("*.npy")):
    # Apply the earlier Option 1 and save.
    np.save(dst / f.name, option1(np.load(f), a.win, a.max_bend or None, a.order))
# Done.
print("saved to", dst)
