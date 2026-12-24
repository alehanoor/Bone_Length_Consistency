"""Pack the TEST sets into one small, portable folder to upload to Kaggle (frames are copied, paths made relative).
Run on your laptop after the 02 / 02d / 02e prepare scripts:
  python 13_pack_for_kaggle.py --out C:\\datasets\\bone_test
Then upload the folder  bone_test  to Kaggle as a private dataset named  bone-test."""
# argparse: options; shutil: copy files.
import argparse, shutil
# Path: file paths.
from pathlib import Path
# tqdm: progress bar.
from tqdm import tqdm
# Project folder and helpers for the video folders.
from common import PROJECT, seq_dirs, read_frames_txt

# Command-line options.
ap = argparse.ArgumentParser()
# Output folder.
ap.add_argument("--out", required=True)
# Which test sets.
ap.add_argument("--sets", nargs="+", default=["dexycb_test", "ho3d_test", "freihand_test"])
# Read the options.
a = ap.parse_args()
# Output folder; total size counter.
out, total = Path(a.out), 0
# Copy each test set's frames into one portable folder, so it works on Kaggle exactly as on the laptop.
for name in a.sets:
    # Its folder.
    src = PROJECT / "data" / name
    # Not prepared?
    if not src.exists():
        # Skip it.
        print("skipping (not prepared):", name); continue
    # For every video:
    for d in tqdm(seq_dirs(src), desc=name):
        # Its output folder.
        o = out / name / d.name
        # Create the frames folder.
        (o / "frames").mkdir(parents=True, exist_ok=True)
        # New (relative) frame paths.
        rel = []
        # For every frame:
        for k, f in enumerate(read_frames_txt(d)):
            # New name 000000.jpg, 000001.jpg, ...
            dst = o / "frames" / f"{k:06d}{Path(f).suffix}"
            # Not copied yet?
            if not dst.exists():
                # Copy it.
                shutil.copy2(f, dst)
            # Add its size.
            total += dst.stat().st_size
            # Relative path.
            rel.append(f"frames/{dst.name}")
        # Write the new frame list.
        (o / "frames.txt").write_text("\n".join(rel))
        # The annotation files:
        for extra in ["gt.npy", "gt2d.npy", "side.txt", "single.flag"]:
            # if present,
            if (d / extra).exists():
                # copy them.
                shutil.copy2(d / extra, o / extra)
# Done, with the total size.
print(f"done: {out}  ({total / 1e6:.0f} MB of images)")
