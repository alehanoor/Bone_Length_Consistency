"""Run MediaPipe on every sequence folder (or on one video of your own).
  python 03_run_mediapipe.py --data ../data/dexycb_test                 -> results/preds/mediapipe/<seq>.npy
  python 03_run_mediapipe.py --video myhand.mp4 --out myhand_mp.npy     -> one video"""
# argparse: options.
import argparse
# Path: file paths.
from pathlib import Path
# OpenCV (images) and numpy (arrays).
import cv2, numpy as np
# MediaPipe.
import mediapipe as mp
# MediaPipe's hand-landmarker interface.
from mediapipe.tasks.python import BaseOptions, vision
# tqdm: progress bar.
from tqdm import tqdm
# Project folder and helpers for the test videos.
from common import PROJECT, seq_dirs, read_frames_txt

# Command-line options.
ap = argparse.ArgumentParser()
# A folder of videos, OR one video file and its output file.
ap.add_argument("--data"); ap.add_argument("--video"); ap.add_argument("--out")
# Model file.
ap.add_argument("--model", default=str(PROJECT / "models" / "hand_landmarker.task"))
# Name of the result set.
ap.add_argument("--name", default="mediapipe")
# Frame rate for the timestamps.
ap.add_argument("--fps", type=float, default=30)
# Limit for quick tests.
ap.add_argument("--max_seqs", type=int, default=None)
# Still images instead of video.
ap.add_argument("--image_mode", action="store_true", help="unrelated still images (FreiHAND): no tracking between frames")
# Read the options.
a = ap.parse_args()


# Read the frames of a video file one by one.
def frames_from_video(path):
    # Open the video.
    cap = cv2.VideoCapture(path)
    # Stop if it cannot be opened.
    assert cap.isOpened(), f"cannot open {path}"
    # Until the end:
    while True:
        # Read a frame.
        ok, f = cap.read()
        # No more frames?
        if not ok:
            # Stop.
            return
        # Hand the frame to the caller.
        yield f


# Run MediaPipe frame by frame. VIDEO mode follows the hand between frames;
# IMAGE mode treats every image on its own (for unrelated still images).
def track(frame_iter, fps, stills=False):
    # Model and mode settings.
    opts = vision.HandLandmarkerOptions(base_options=BaseOptions(model_asset_path=a.model),
                                        running_mode=vision.RunningMode.IMAGE if stills else vision.RunningMode.VIDEO, num_hands=1)
    # One result per frame.
    res = []
    # Create MediaPipe (closed automatically at the end).
    with vision.HandLandmarker.create_from_options(opts) as lm:
        # For every frame:
        for i, bgr in enumerate(frame_iter):
            # Convert BGR -> RGB and wrap it as a MediaPipe image.
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            # Run MediaPipe (with a timestamp in ms in video mode).
            r = lm.detect(img) if stills else lm.detect_for_video(img, int(1000 * i / fps))
            # Keep MediaPipe's 3D 'world' landmarks (metres, centred on the hand); no hand -> 21 NaN joints.
            res.append([[p.x, p.y, p.z] for p in r.hand_world_landmarks[0]] if r.hand_world_landmarks
                       else np.full((21, 3), np.nan))
    # All frames as one array.
    return np.array(res, np.float32)


# A single video file?
if a.video:
    # Run and save.
    out = np.save(a.out or "mediapipe_out.npy", track(frames_from_video(a.video), a.fps))
    # Done.
    print("saved", a.out)
# A folder of test videos:
else:
    # Output folder.
    dest = PROJECT / "results" / "preds" / a.name
    # Create it.
    dest.mkdir(parents=True, exist_ok=True)
    # For every video:
    for d in tqdm(seq_dirs(a.data)[: a.max_seqs]):
        # Already done?
        if (dest / f"{d.name}.npy").exists():
            # Skip it.
            continue
        # Run MediaPipe on its frames and save (image mode for still images).
        np.save(dest / f"{d.name}.npy", track((cv2.imread(f) for f in read_frames_txt(d)), a.fps, a.image_mode or (d / "single.flag").exists()))
    # Done.
    print("saved to", dest)
