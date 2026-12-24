"""Run WiLoR on every sequence folder. Produces three result sets per run:
  <name>          = WiLoR joints as predicted
  <name>_medbeta  = same, but ONE hand shape (median betas) for the whole video  (no training needed)
Examples (run inside the 'wilor' conda environment):
  python 10_wilor_infer.py --wilor_dir C:\\path\\WiLoR --data ../data/dexycb_test --name wilor
  python 10_wilor_infer.py --wilor_dir C:\\path\\WiLoR --data ../data/dexycb_test --name wilor_ft --finetuned ..\\checkpoints\\finetuned.pt"""
# argparse: options; os: paths.
import argparse, os
# Path: file paths.
from pathlib import Path
# This script's folder.
a_dir = Path(__file__).resolve().parent
import wilor_env                                   # noqa  (must be first)
# OpenCV, numpy, PyTorch.
import cv2, numpy as np, torch
# tqdm: progress bar.
from tqdm import tqdm
# Project folder and helpers for the test videos.
from common import PROJECT, seq_dirs, read_frames_txt

# Command-line options.
ap = argparse.ArgumentParser()
# WiLoR folder and test folder.
ap.add_argument("--wilor_dir", required=True); ap.add_argument("--data", required=True)
# Name of the result set, and an optional fine-tuned checkpoint.
ap.add_argument("--name", default="wilor"); ap.add_argument("--finetuned", default=None)
# Limit for quick tests.
ap.add_argument("--max_seqs", type=int, default=None)
# Read the options.
a = ap.parse_args()
# Absolute paths (the working folder changes when WiLoR is loaded).
data, finetuned = os.path.abspath(a.data), (os.path.abspath(a.finetuned) if a.finetuned else None)
# Predictions folder.
dest = PROJECT / "results" / "preds"
# Create the two output folders.
(dest / a.name).mkdir(parents=True, exist_ok=True); (dest / (a.name + "_medbeta")).mkdir(parents=True, exist_ok=True)

# GPU if there is one.
device = "cuda" if torch.cuda.is_available() else "cpu"
# Load WiLoR; with --finetuned our trained last layers are loaded on top (Option 2a / 2b).
model, cfg = wilor_env.load_model(a.wilor_dir, finetuned, device)
# YOLO: WiLoR's hand detector.
from ultralytics import YOLO
# WiLoR's crop preparation.
from wilor.datasets.vitdet_dataset import ViTDetDataset
# WiLoR first finds the hand with this detector, then estimates the 3D hand inside the box.
detector = YOLO("./pretrained_models/detector.pt").to(device)


# No gradients needed (only predicting).
@torch.no_grad()
# Run WiLoR on every frame of one video.
def run_sequence(frames):
    # Joints, and MANO parameters per frame: orientation, pose, shape (betas), left / right sign.
    J, GO, HP, B, R = [], [], [], [], []
    # For every frame:
    for f in frames:
        # Read the image.
        img = cv2.imread(f)
        # Find hands (confidence at least 0.3).
        det = detector(img, conf=0.3, verbose=False)[0]
        # No hand?
        if len(det.boxes) == 0:
            # Store 'none' and move on.
            J.append(None); continue
        k = int(det.boxes.conf.argmax())                              # one hand: most confident box
        # Its box.
        box = det.boxes.xyxy[k].cpu().numpy()[None]
        # Right hand (1) or left hand (0).
        right = det.boxes.cls[k].cpu().numpy()[None]
        # Cut the crop exactly as WiLoR expects.
        item = ViTDetDataset(cfg, img, box, right, rescale_factor=2.0)[0]
        # As a batch of one image on the device.
        batch = {"img": torch.as_tensor(item["img"]).float()[None].to(device)}
        # WiLoR predicts the parameters of the MANO hand model; the 21 3D joints come from that model.
        out = model(batch)
        sign = 2 * float(right[0]) - 1                                 # left hands were mirrored: mirror back
        # The 21 joints, mirrored back for a left hand.
        j = out["pred_keypoints_3d"][0, :21].cpu().numpy().copy(); j[:, 0] *= sign
        # Keep them.
        J.append(j)
        # MANO parameters.
        p = out["pred_mano_params"]
        # Keep orientation, pose and shape of this frame.
        GO.append(p["global_orient"][0].cpu()); HP.append(p["hand_pose"][0].cpu()); B.append(p["betas"][0].cpu()); R.append(sign)
    # Frames with a hand.
    ok = [j is not None for j in J]
    # Output, NaN = no hand.
    full = np.full((len(frames), 21, 3), np.nan, np.float32)
    # For every frame:
    for t, j in enumerate(J):
        # Hand found?
        if j is not None:
            # Store its joints.
            full[t] = j
    # Second output for the 'medbeta' variant.
    med = np.full_like(full, np.nan)
    # 'medbeta': one hand shape (median MANO shape over the video) for all frames,
    # a no-training way to make the bones more constant (an extra comparison).
    if B:
        # Median shape, repeated for every frame.
        b_med = torch.stack(B).median(0).values[None].expand(len(B), -1).to(device)
        # Rebuild every frame's hand with that one shape.
        o = model.mano(global_orient=torch.stack(GO).to(device), hand_pose=torch.stack(HP).to(device), betas=b_med, pose2rot=False)
        # Its joints, mirrored back for left hands.
        jm = o.joints[:, :21].cpu().numpy().copy(); jm[:, :, 0] *= np.array(R)[:, None]
        # Store them.
        med[np.where(ok)[0]] = jm
    # Return both versions.
    return full, med


# For every test video:
for d in tqdm(seq_dirs(data)[: a.max_seqs]):
    # Already done?
    if (dest / a.name / f"{d.name}.npy").exists():
        # Skip it.
        continue
    # Run WiLoR.
    full, med = run_sequence(read_frames_txt(d))
    # Save the normal result.
    np.save(dest / a.name / f"{d.name}.npy", full)
    # The one-shape trick only makes sense for videos.
    if not (d / "single.flag").exists():                                  # one-hand-shape trick only makes sense for videos
        # Save the medbeta result.
        np.save(dest / (a.name + "_medbeta") / f"{d.name}.npy", med)
# Done.
print("saved to", dest / a.name, "and", dest / (a.name + "_medbeta"))
