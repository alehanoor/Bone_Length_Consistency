"""Shared helpers. Joint order everywhere: 0 wrist, 1-4 thumb, 5-8 index, 9-12 middle, 13-16 ring, 17-20 little.
All skeletons are numpy arrays (T, 21, 3) in METRES. NaN = hand not found in that frame."""
# Path: file and folder paths that work on Windows and Linux.
from pathlib import Path
# numpy: arrays.
import numpy as np

# Project root (the folder above src/); every path is built from it.
PROJECT = Path(__file__).resolve().parents[1]
# The 20 bones as (start joint, end joint). The first bone of each finger starts at the wrist (0).
BONES = [(0 if c % 4 == 1 else c - 1, c) for c in range(1, 21)]      # (parent, child), wrist outwards
# HO3D numbers its joints in a different order; this list reorders them into ours.
HO3D_TO_STD = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
# Bone names thumb_1 ... little_4 (index_2 = index finger, knuckle to middle joint).
BONE_NAMES = [f"{f}_{i}" for f in ("thumb", "index", "middle", "ring", "little") for i in range(1, 5)]


# Convert HO3D joints to our order and our camera axes.
def ho3d_to_std(j):
    """HO-3D joint order + OpenGL axes -> standard order + normal camera axes."""
    # Reorder the joints; flip y and z (OpenGL axes point the other way).
    return j[..., HO3D_TO_STD, :] * np.array([1.0, -1.0, -1.0])


# Length of each of the 20 bones in every frame = distance between its two joints.
def bone_lengths(x):
    # For every bone: distance child - parent; stacked into a (frames, 20) table.
    return np.stack([np.linalg.norm(x[:, c] - x[:, p], axis=-1) for p, c in BONES], 1)


# ------------------------------------------------------------------ Option 1
# The functions in this section are the EARLIER Option 1 (median bone lengths, script 04).
# They are kept because they give the 'median fix' row of the ablation table.
# The final Option 1 is in hand3d/ and is run by script 15.
def smooth(x, win=5):
    """Centred moving average that skips missing frames (offline)."""
    # Output (NaN by default) and half the window size.
    out, h = np.full_like(x, np.nan), win // 2
    # For every frame:
    for t in range(len(x)):
        # No hand in this frame?
        if np.isnan(x[t]).any():
            # Leave it as NaN.
            continue
        # The frames around it (the window).
        w = x[max(0, t - h): t + h + 1]
        # Average of the valid frames in the window.
        out[t] = w[~np.isnan(w).any((1, 2))].mean(0)
    # Return the smoothed video.
    return out


# If a finger bends more than max_deg between two bones, turn the bone back to max_deg.
def _clamp_bend(parent_dir, child_dir, max_deg):
    # cos of the angle between the two bone directions.
    cos = np.clip(parent_dir @ child_dir, -1, 1)
    # Bend already within the limit?
    if np.arccos(cos) <= np.radians(max_deg):
        # Keep the direction.
        return child_dir
    # The part of the child direction perpendicular to the parent bone.
    side = child_dir - cos * parent_dir
    # Its length.
    n = np.linalg.norm(side)
    # Bone exactly backwards (no perpendicular part)?
    if n < 1e-8:
        # Then continue straight.
        return parent_dir
    # The limit in radians.
    a = np.radians(max_deg)
    # New direction: exactly max_deg away from the parent, on the same side as before.
    return np.cos(a) * parent_dir + np.sin(a) * side / n


# Fixed bone lengths: keep each bone's direction, force its length.
def fix_bones(x, lengths=None, max_bend=None):
    """Keep each bone's direction, force its length, rebuild from wrist to fingertips."""
    # No lengths given?
    if lengths is None:
        # Use the median length of each bone over the video.
        lengths = np.nanmedian(bone_lengths(x), 0)
    # Output starts as a copy.
    out = x.copy()
    # For every frame:
    for t in range(len(x)):
        # No hand?
        if np.isnan(x[t]).any():
            # Skip.
            continue
        # Directions used so far (for the bend limit).
        dirs = {}
        # For every bone from the wrist outwards:
        for i, (p, c) in enumerate(BONES):
            # Observed bone vector.
            d = x[t, c] - x[t, p]
            # Unit direction.
            d = d / (np.linalg.norm(d) + 1e-9)
            # Bend limit switched on (and the parent bone exists)?
            if max_bend is not None and p in dirs:
                # Clamp the bend.
                d = _clamp_bend(dirs[p], d, max_bend)
            # Remember this direction.
            dirs[c] = d
            # New joint = corrected parent + fixed length x direction.
            out[t, c] = out[t, p] + lengths[i] * d
    # Return the corrected video.
    return out


# Smooth a direction over time: average nearby frames, then make it length 1 again.
def _smooth_dirs(d, win):
    """Moving average of unit vectors over time (then back to length 1). d: (T,3)."""
    # Output and half window.
    out, h = np.full_like(d, np.nan), win // 2
    # For every frame:
    for t in range(len(d)):
        # Missing?
        if np.isnan(d[t]).any():
            # Skip.
            continue
        # Nearby frames.
        w = d[max(0, t - h): t + h + 1]
        # Keep only valid ones.
        w = w[~np.isnan(w).any(1)]
        # Their average direction.
        m = w.mean(0)
        # Its length.
        n = np.linalg.norm(m)
        # Back to length 1 (or the original if the average is 0).
        out[t] = m / n if n > 1e-8 else d[t]
    # Return.
    return out


# Earlier Option 1 (offline, it needs the whole video): median lengths, fixed bones,
# smoothed directions and a bend limit. Its results are in results/preds/option1.
def option1(x, win=5, max_bend=110, order="proposal"):
    """Option 1, in the order of the proposal:
       1. measure the 20 bone lengths over the video, keep ONE value per bone (median)
       2. every frame: keep each bone's direction, set it to that length, wrist -> fingertips
       3. smooth the motion between frames and keep joint angles inside natural limits
          (smoothing is done on the wrist position and on the bone DIRECTIONS, so the lengths stay exactly fixed)
       order='smooth_first' = the older variant (smooth joints, then fix lengths) for the ablation table."""
    # Step 1: one length per bone = median over the whole video.
    lengths = np.nanmedian(bone_lengths(x), 0)
    # Older variant for the ablation?
    if order == "smooth_first":
        # Smooth the joints first...
        y = smooth(x, win) if win and win > 1 else x
        # ...then fix the lengths.
        return fix_bones(y, lengths, max_bend)
    y = fix_bones(x, lengths, None)                                              # steps 1 + 2
    # Nothing more to do?
    if not (win and win > 1) and not max_bend:
        # Return the fixed hand.
        return y
    # Number of frames.
    T = len(y)
    # Smooth the wrist position over time.
    wrist = smooth(y[:, :1], win) if win and win > 1 else y[:, :1].copy()
    dirs = np.stack([(y[:, c] - y[:, p]) / (np.linalg.norm(y[:, c] - y[:, p], axis=-1, keepdims=True) + 1e-9)
                     for p, c in BONES], 1)                                      # (T,20,3)
    # Smoothing switched on?
    if win and win > 1:
        dirs = np.stack([_smooth_dirs(dirs[:, i], win) for i in range(20)], 1)   # step 3: smooth
    # Output starts as a copy.
    out = y.copy()
    # Put in the smoothed wrist.
    out[:, 0] = wrist[:, 0]
    # For every frame:
    for t in range(T):
        # Missing wrist or direction?
        if np.isnan(out[t, 0]).any() or np.isnan(dirs[t]).any():
            # Mark the frame as no hand.
            out[t] = np.nan
            # Next frame.
            continue
        # Directions used so far (for the bend limit).
        used = {}
        # For every bone from the wrist outwards:
        for i, (p, c) in enumerate(BONES):
            # Its smoothed direction.
            d = dirs[t, i]
            # Bend limit on?
            if max_bend and p in used:
                d = _clamp_bend(used[p], d, max_bend)                            # step 3: angle limits
            # Remember the direction.
            used[c] = d
            # New joint = corrected parent + fixed length x direction.
            out[t, c] = out[t, p] + lengths[i] * d
    # Return the corrected video.
    return out


# ------------------------------------------------------------------ metrics (mm)
# Make the joints wrist-relative (the wrist moves to 0, 0, 0).
def _root(x):
    # Subtract the wrist from every joint.
    return x - x[:, :1]


# Procrustes alignment (rotation + scale + shift found with SVD), used for PA-MPJPE.
def _pa(p, g):
    # Centre of each hand.
    mp, mg = p.mean(0), g.mean(0)
    # Both hands moved to their centres.
    a, b = p - mp, g - mg
    # SVD gives the best rotation.
    u, s, vt = np.linalg.svd(a.T @ b)
    # Avoid a mirror image.
    d = np.array([1, 1, np.sign(np.linalg.det(u @ vt))])
    # The rotation.
    r = (u * d) @ vt
    # Best scale, rotate, then move onto the true hand.
    return (s * d).sum() / (a ** 2).sum() * a @ r + mg


# The scores used in every result table (all converted to mm):
# bone_std_mm     - how much each bone's length changes over the video (0 = constant)
# bone_len_err_mm - difference between predicted and true bone lengths
# mpjpe_mm        - distance of the joints to the truth, with both wrists at the same point
# pa_mpjpe_mm     - the same after the best rotation / scale overlay (shape error only)
# accel_err_mm    - jitter: difference between predicted and true acceleration
def evaluate(pred, gt):
    """One video, one hand. Both (T,21,3) metres, same frames."""
    # Same number of frames?
    assert len(pred) == len(gt)
    # Frames where both the prediction and the truth exist.
    ok = ~np.isnan(pred).any((1, 2)) & ~np.isnan(gt).any((1, 2))
    # Both hands wrist-relative.
    p, g = _root(pred), _root(gt)
    res = {
        # Std of every bone over time, averaged over bones; m -> mm.
        "bone_std_mm": 1000 * np.nanmean(np.nanstd(bone_lengths(pred), 0)),
        # Average difference to the true bone lengths.
        "bone_len_err_mm": 1000 * np.nanmean(np.abs(bone_lengths(pred) - bone_lengths(gt))[ok]) if ok.any() else np.nan,
        # Average joint distance (joint 0, the wrist, is skipped: it is always 0).
        "mpjpe_mm": 1000 * np.linalg.norm(p[ok] - g[ok], axis=-1)[:, 1:].mean() if ok.any() else np.nan,
        # The same after Procrustes alignment, frame by frame.
        "pa_mpjpe_mm": 1000 * np.mean([np.linalg.norm(_pa(a, b) - b, axis=-1).mean() for a, b in zip(p[ok], g[ok])]) if ok.any() else np.nan,
    }
    # Second difference over time = acceleration of every joint.
    ap = np.diff(p, 2, axis=0)
    # The true acceleration.
    ag = np.diff(g, 2, axis=0)
    # Jitter = average difference between the two accelerations.
    res["accel_err_mm"] = 1000 * np.nanmean(np.linalg.norm(ap - ag, axis=-1)) if len(p) > 2 and ok.any() else np.nan
    # Return all scores.
    return res


# ------------------------------------------------------------------ folders
# List the test videos of a folder.
def seq_dirs(folder):
    """Every sub-folder that contains gt.npy."""
    # Every sub-folder that has a gt.npy file, sorted.
    return sorted(p for p in Path(folder).iterdir() if (p / "gt.npy").exists())


# Read the image paths of one video.
def read_frames_txt(seq_dir):
    """Image paths of a sequence. Relative paths (packed folders) are resolved against the sequence folder."""
    # As a Path.
    seq_dir = Path(seq_dir)
    # Result list.
    out = []
    # For every line of frames.txt:
    for l in open(seq_dir / "frames.txt"):
        # Remove spaces / line ends.
        l = l.strip()
        # Skip empty lines.
        if l:
            # Relative path -> make it relative to the video folder.
            out.append(l if Path(l).is_absolute() else str(seq_dir / l))
    # Return the paths.
    return out


# Every dataset is stored the same way: frames.txt (image paths), gt.npy (true 3D joints),
# gt2d.npy (true 2D joints) and side.txt (left or right hand).
def save_seq(seq_dir, frames, gt3d, gt2d, side):
    # As a Path.
    seq_dir = Path(seq_dir)
    # Create the folder.
    seq_dir.mkdir(parents=True, exist_ok=True)
    # Image paths, one per line.
    (seq_dir / "frames.txt").write_text("\n".join(frames))
    # True 3D joints.
    np.save(seq_dir / "gt.npy", np.asarray(gt3d, np.float32))
    # True 2D joints.
    np.save(seq_dir / "gt2d.npy", np.asarray(gt2d, np.float32))
    # Left or right hand.
    (seq_dir / "side.txt").write_text(side)
