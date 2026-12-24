"""Make the SMALL training set for WiLoR (run on your laptop, then upload to Kaggle).
Reads sequence folders (from 02*_prepare_*.py), cuts 256x256 hand crops exactly like WiLoR does (box x2, aspect 3:4),
mirrors left hands, and saves clips of consecutive frames.
  python 09_make_crops.py --seqs ../data/dexycb_train ../data/ho3d_train --out D:\\bone_prep --stride 3 --max_clips 3000
  python 09_make_crops.py --seqs ../data/freihand_train --out D:\\bone_prep --max_clips 2000        (single images)"""
# argparse: options; json: the clip list; random: shuffling.
import argparse, json, random
# Path: file paths.
from pathlib import Path
# OpenCV (images) and numpy (arrays).
import cv2, numpy as np
# tqdm: progress bar.
from tqdm import tqdm
# Helpers for the video folders.
from common import seq_dirs, read_frames_txt

# Command-line options.
ap = argparse.ArgumentParser()
# Input folders and the output folder.
ap.add_argument("--seqs", nargs="+", required=True); ap.add_argument("--out", required=True)
# Frames per clip (4) and the gap between frames (every 3rd frame).
ap.add_argument("--clip_len", type=int, default=4); ap.add_argument("--stride", type=int, default=3)
# Maximum clips per input folder.
ap.add_argument("--max_clips", type=int, default=3000, help="per source folder")
# Read the options.
a = ap.parse_args()
# Create the output folder.
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
# Fixed random seed, so the same clips are chosen every time.
random.seed(0)


# Cut a hand crop the same way WiLoR does at test time (box enlarged 2x, 256x256).
# Left hands are mirrored, because WiLoR works on right hands.
def crop(img, kp2d, left):
    # Smallest and largest x, y of the true 2D joints = box around the hand.
    x0, y0 = kp2d.min(0); x1, y1 = kp2d.max(0)
    # Box centre, and the box made 2x bigger.
    cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, 2.0 * (x1 - x0), 2.0 * (y1 - y0)
    # At least 8 pixels.
    w, h = max(w, 8), max(h, 8)
    # Make the box 3:4 (192 x 256) like WiLoR expects ...
    if h / w < 256 / 192:                                   # same rule as WiLoR's expand_to_aspect_ratio
        # ... by growing the height ...
        h = max(w * 256 / 192, h)
    # ... or ...
    else:
        # ... by growing the width.
        w = max(h * 192 / 256, w)
    # Square side.
    size = max(w, h)
    # Scale so the square becomes 256 pixels.
    s = 256 / size
    # Matrix that moves and scales the square to a 256x256 image.
    M = np.array([[s, 0, -s * (cx - size / 2)], [0, s, -s * (cy - size / 2)]], np.float32)
    # Cut and resize.
    patch = cv2.warpAffine(img, M, (256, 256), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    # Mirror left hands.
    return patch[:, ::-1] if left else patch


# Continue an existing clip list if there is one.
index = json.load(open(out / "index.json")) if (out / "index.json").exists() else []
# For every input folder:
for src in a.seqs:
    # Its name and its clips.
    name, clips = Path(src).name, []
    # For every video in it:
    for d in seq_dirs(src):
        # Frame paths, true 3D joints, true 2D joints.
        frames, g3, g2 = read_frames_txt(d), np.load(d / "gt.npy"), np.load(d / "gt2d.npy")
        # Left hand?
        left = (d / "side.txt").read_text().strip() == "left"
        # Frames that have both annotations.
        ok = ~np.isnan(g3).any((1, 2)) & ~np.isnan(g2).any((1, 2))
        # Training samples are short clips of 4 frames, so the bone and jitter losses can compare frames.
        # FreiHAND has single images, so its 'clips' are random groups.
        if (d / "single.flag").exists():                    # single images: random groups, no time
            # Valid images in random order.
            ids = np.where(ok)[0]; np.random.default_rng(0).shuffle(ids)
            # Groups of 4.
            for k in range(0, len(ids) - a.clip_len, a.clip_len):
                # Store (video, frames, not temporal, left).
                clips.append((d, list(ids[k:k + a.clip_len]), False, left))
        else:                                               # video: consecutive (strided) frames
            # Every 3rd frame.
            ids = list(range(0, len(frames), a.stride))
            # Groups of 4 consecutive (strided) frames.
            for k in range(0, len(ids) - a.clip_len + 1, a.clip_len):
                # This group.
                c = ids[k:k + a.clip_len]
                # All 4 frames annotated?
                if all(ok[i] for i in c):
                    # Store (video, frames, temporal, left).
                    clips.append((d, c, True, left))
    # Shuffle the clips.
    random.shuffle(clips)
    # For the first max_clips clips:
    for n, (d, c, temporal, left) in enumerate(tqdm(clips[: a.max_clips], desc=name)):
        # Load the annotations.
        g3, g2, frames = np.load(d / "gt.npy"), np.load(d / "gt2d.npy"), None
        # Frame paths.
        frames = (d / "frames.txt").read_text().split("\n")
        # Folder for this clip.
        cd = out / name / f"{d.name}_{n:05d}"; cd.mkdir(parents=True, exist_ok=True)
        # Joints of the clip.
        J = []
        # For every frame of the clip:
        for k, i in enumerate(c):
            # Cut and save the hand crop.
            cv2.imwrite(str(cd / f"{k}.jpg"), crop(cv2.imread(frames[i]), g2[i], left), [cv2.IMWRITE_JPEG_QUALITY, 95])
            # True 3D joints relative to the wrist.
            j = g3[i] - g3[i][0]
            # Left hand?
            if left:
                # Mirror in x, like the image.
                j = j * np.array([-1, 1, 1], np.float32)
            # Keep them.
            J.append(j)
        # Save the clip's joints.
        np.save(cd / "joints.npy", np.array(J, np.float32))
        # Add the clip to the list (and whether it is a real video clip).
        index.append({"dir": str(cd.relative_to(out)).replace("\\", "/"), "temporal": temporal})
# Save the clip list.
json.dump(index, open(out / "index.json", "w"))
# Done.
print("total clips in index.json:", len(index))
