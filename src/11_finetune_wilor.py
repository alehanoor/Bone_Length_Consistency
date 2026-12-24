"""Fine-tune the LAST layers of WiLoR with the kinematic loss.  Meant for Kaggle (also works on a laptop with --batch 1 --tiny).
Frozen: patch embedding + first (32 - K) transformer blocks.   Trained: last K blocks, last norm, token heads, refinement net.
  python 11_finetune_wilor.py --wilor_dir /kaggle/working/WiLoR --prep /kaggle/input/bone-prep --out /kaggle/working/ckpt"""
# argparse: options; json: clip list; os: files; time: the 12-hour limit.
import argparse, json, os, time
# Path: file paths.
from pathlib import Path
import wilor_env                                   # noqa  (must be first)
# OpenCV, numpy, PyTorch.
import cv2, numpy as np, torch
# PyTorch tools that feed the data in batches.
from torch.utils.data import DataLoader, Dataset
# Our kinematic loss (losses.py).
from losses import kinematic_loss

# Command-line options.
ap = argparse.ArgumentParser()
# WiLoR folder, training clips folder, output folder.
ap.add_argument("--wilor_dir", required=True); ap.add_argument("--prep", required=True); ap.add_argument("--out", required=True)
# How many of the last transformer blocks are trained (4), and clips per step.
ap.add_argument("--last_blocks", type=int, default=4); ap.add_argument("--batch", type=int, default=2, help="clips per step")
# Learning rate and number of passes over the data.
ap.add_argument("--lr", type=float, default=1e-5); ap.add_argument("--epochs", type=int, default=3)
# Loss weights: bone, acceleration, angle (2a: 1 / 0.5 / 0.1; 2b: 50 / 2 / 5).
ap.add_argument("--w_bone", type=float, default=1.0); ap.add_argument("--w_acc", type=float, default=0.5); ap.add_argument("--w_ang", type=float, default=0.1)
# Stop in time for Kaggle's 12-hour limit.
ap.add_argument("--hours", type=float, default=11.0, help="stop and save after this many hours (Kaggle limit is 12)")
# Save every 200 steps; optionally continue from a saved checkpoint.
ap.add_argument("--save_every", type=int, default=200); ap.add_argument("--resume", default=None)
# Quick test with only 40 clips.
ap.add_argument("--tiny", action="store_true", help="only 40 clips: a quick test that everything runs")
# Read the options.
a = ap.parse_args()
# Absolute paths; create the output folder.
prep, out = Path(a.prep).resolve(), Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
# Start time; train on the GPU.
t_start, dev = time.time(), "cuda"
# Load the pretrained WiLoR.
model, cfg = wilor_env.load_model(a.wilor_dir, None, dev)
# WiLoR's image normalisation values.
MEAN, STD = 255 * np.array(cfg.MODEL.IMAGE_MEAN, np.float32), 255 * np.array(cfg.MODEL.IMAGE_STD, np.float32)


# Feeds the training clips to PyTorch.
class Clips(Dataset):
    # The list of clips.
    def __init__(self, items): self.items = items
    # Number of clips.
    def __len__(self): return len(self.items)
    # Load clip number i.
    def __getitem__(self, i):
        # Its folder.
        it = self.items[i]; d = prep / it["dir"]
        # True joints of its 4 frames, metres -> mm.
        J = np.load(d / "joints.npy") * 1000.0                                   # metres -> mm
        # Read the 4 crops, BGR -> RGB, and normalise them like WiLoR does.
        imgs = [(cv2.imread(str(d / f"{k}.jpg"))[:, :, ::-1].astype(np.float32) - MEAN) / STD for k in range(len(J))]
        # Return images, joints, and whether it is a real video clip (1) or a FreiHAND group (0).
        return torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2), torch.from_numpy(J), float(it["temporal"])


# The clip list made by 09_make_crops.py.
items = json.load(open(prep / "index.json"))
# Shuffle it the same way every time.
rng = np.random.default_rng(0); rng.shuffle(items)
# Quick test: only 40 clips.
if a.tiny: items = items[:40]
# 5% of the clips are kept aside for validation.
nval = max(2, len(items) // 20)
# Validation data.
val_dl = DataLoader(Clips(items[:nval]), batch_size=a.batch, num_workers=2)
# Training data (shuffled every epoch).
train_dl = DataLoader(Clips(items[nval:]), batch_size=a.batch, shuffle=True, num_workers=2, drop_last=True)
# Show the counts.
print(f"{len(items) - nval} training clips, {nval} validation clips")

# Freeze the whole model, then unfreeze only the last transformer blocks and the output heads.
# Only these learn; the rest keeps what WiLoR learned from its large training data.
for p in model.parameters():
    # Frozen.
    p.requires_grad = False
# The image backbone (a vision transformer).
bb = model.backbone
# The parts that are trained: last 4 blocks, last norm, the pose / shape / camera heads, the refinement net.
train_mods = list(bb.blocks[-a.last_blocks:]) + [bb.last_norm, bb.decpose, bb.decshape, bb.deccam, model.refine_net]
# For each of them:
for m in train_mods:
    # for every weight:
    for p in m.parameters():
        # let it learn.
        p.requires_grad = True
# The trainable weights.
params = [p for p in model.parameters() if p.requires_grad]
# Show how many.
print(f"training {sum(p.numel() for p in params) / 1e6:.1f}M parameters")
# AdamW optimiser with a small learning rate (1e-5): gentle changes to a pretrained model.
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4)
# Step counter.
step = 0
# Continue from a saved checkpoint?
if a.resume and os.path.exists(a.resume):
    # Load it.
    ck = torch.load(a.resume, map_location="cpu", weights_only=False)
    # Restore the weights, the optimiser and the step.
    model.load_state_dict(ck["trainable"], strict=False); opt.load_state_dict(ck["opt"]); step = ck["step"]
    # Say so.
    print("resumed from step", step)
# Inference behaviour for layers like dropout (only the weights change).
model.eval()                                                                         # no dropout/batch-norm updates


# Only the trained weights (a small file instead of the whole model).
def trainable_state():
    # Names of the trainable weights.
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    # Copy them to the CPU.
    return {k: v.cpu() for k, v in model.state_dict().items() if k in names}


# Save a checkpoint (to continue later).
def save(name):
    # Weights, optimiser state and step.
    torch.save({"trainable": trainable_state(), "opt": opt.state_dict(), "step": step}, out / name)


# Run WiLoR on all frames of the clips, convert to mm relative to the wrist, and compute the loss.
def forward(imgs, J, temporal):
    # Clips and frames per clip.
    B, T = imgs.shape[:2]
    # All frames as one batch.
    o = model({"img": imgs.reshape(B * T, *imgs.shape[2:]).to(dev)})
    # The 21 joints, back into clips; metres -> mm.
    pred = o["pred_keypoints_3d"][:, :21].reshape(B, T, 21, 3) * 1000.0
    # Wrist-relative.
    pred = pred - pred[:, :, :1]
    # Joint error + weighted kinematic penalties (losses.py).
    return kinematic_loss(pred, J.to(dev), temporal.float().to(dev), a.w_bone, a.w_acc, a.w_ang)


# Set when the time limit is reached.
done = False
# For every epoch (pass over the data):
for ep in range(a.epochs):
    # For every batch of clips:
    for imgs, J, temporal in train_dl:
        # Forward pass: prediction and loss.
        loss, parts = forward(imgs, J, temporal)
        # One training step: clear gradients, backpropagate, clip gradients, update the weights; count it.
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); step += 1
        # Every 20 steps:
        if step % 20 == 0:
            # print the loss and its parts.
            print(f"ep {ep} step {step} loss {loss.item():.2f} " + " ".join(f"{k} {v:.2f}" for k, v in parts.items()), flush=True)
        # Every 200 steps:
        if step % a.save_every == 0:
            # save a checkpoint.
            save("last.pt")
        # Kaggle sessions end after 12 hours, so stop in time.
        if time.time() - t_start > a.hours * 3600:
            # Stop.
            done = True; break
    # After each epoch, without gradients:
    with torch.no_grad():
        # loss parts on the validation clips.
        v = [forward(i, j, t)[1] for i, j, t in val_dl]
    # Print their averages.
    print(f"== epoch {ep} validation:", {k: round(float(np.mean([x[k] for x in v])), 2) for k in v[0]}, flush=True)
    # Save a checkpoint.
    save("last.pt")
    # Time limit reached?
    if done: break
# Save the final fine-tuned weights (finetuned.pt).
torch.save({"trainable": trainable_state()}, out / "finetuned.pt")
# Done.
print("saved", out / "finetuned.pt")
