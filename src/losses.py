"""The 'kinematic' penalties from the proposal (all in millimetres). Tensors: (B, T, 21, 3), root = wrist."""
# PyTorch.
import torch

# The 20 bones as (start joint, end joint).
BONES = [(0 if c % 4 == 1 else c - 1, c) for c in range(1, 21)]
# Start joints and end joints as two lists.
_P = [b[0] for b in BONES]; _C = [b[1] for b in BONES]


# Length of each of the 20 bones in every frame of every clip.
def bone_len(j):
    # End joint - start joint, then its length.
    return (j[..., _C, :] - j[..., _P, :]).norm(dim=-1)                  # (B,T,20)


# Penalty for fingers bending too far.
def angle_excess(j, max_deg=110.0, thumb_max=90.0):
    """Degrees by which the bend between neighbouring bones of a finger goes past its limit (bend size only)."""
    # All bones, grouped as 5 fingers x 4 bones.
    b = (j[..., _C, :] - j[..., _P, :]).reshape(*j.shape[:-2], 5, 4, 3)
    # Pairs of neighbouring bones in each finger.
    u, v = b[..., :-1, :], b[..., 1:, :]
    # cos of the angle between them.
    cos = (u * v).sum(-1) / (u.norm(dim=-1) * v.norm(dim=-1) + 1e-8)
    # The angle in degrees.
    ang = torch.rad2deg(torch.acos(cos.clamp(-1 + 1e-6, 1 - 1e-6)))     # (B,T,5,3)
    # Limit 110 degrees, 90 for the thumb.
    lim = torch.full((5, 1), max_deg, device=j.device); lim[0] = thumb_max
    # Only the degrees PAST the limit count (relu); averaged.
    return torch.relu(ang - lim).mean()


# The training loss of Option 2.
def kinematic_loss(pred, gt, temporal, w_bone=1.0, w_acc=0.5, w_ang=0.1):
    """pred, gt: (B,T,21,3) root-relative mm.  temporal: (B,) 1.0 for real video clips, 0.0 for FreiHAND groups."""
    # Number of real video clips in the batch.
    n = temporal.sum().clamp(min=1.0)
    # 1. Joint loss: the predicted joints should be close to the true joints.
    l_joint = (pred - gt).abs().mean()
    # Bone lengths of the prediction.
    L = bone_len(pred)
    # 2. Bone loss: each bone should have the same length in every frame of the clip
    # (difference from its mean over the clip). Only for real video clips.
    l_bone = ((L - L.mean(1, keepdim=True)).abs().mean((1, 2)) * temporal).sum() / n          # same bone, same length over time
    # 3. Acceleration loss (needs at least 3 frames):
    if pred.shape[1] >= 3:
        # predicted acceleration of every joint,
        ap = pred[:, 2:] - 2 * pred[:, 1:-1] + pred[:, :-2]
        # true acceleration,
        ag = gt[:, 2:] - 2 * gt[:, 1:-1] + gt[:, :-2]
        # difference -> joints must not jump between frames. Only for real video clips.
        l_acc = ((ap - ag).abs().mean((1, 2, 3)) * temporal).sum() / n                       # joints must not jump
    # Fewer than 3 frames:
    else:
        # no acceleration loss.
        l_acc = pred.sum() * 0
    # 4. Angle loss.
    l_ang = angle_excess(pred)                                                                # joints must not bend too far
    # Weighted sum. The weights decide how strongly each rule is enforced (2a gentle; 2b a 50x stronger bone weight).
    total = l_joint + w_bone * l_bone + w_acc * l_acc + w_ang * l_ang
    # Return the total and each part (for the printouts).
    return total, dict(joint=l_joint.item(), bone=l_bone.item(), acc=l_acc.item(), ang=l_ang.item())
