"""Evaluation metrics (Table 2 of the proposal). All distances in mm.

Sequences are arrays (T, 21, 3). Frames where a method has no detection are
NaN and are skipped (and counted in the tracking-loss rate).
"""
# Lets type hints name a class before it is defined.
from __future__ import annotations

# numpy: maths on arrays.
import numpy as np

# Checks whether a hand has an impossible finger bend.
from .kinematics import angle_violation
# Measures the 20 bone lengths of a hand.
from .skeleton import bone_lengths


# A frame counts only if all 21 joints exist (NaN = the method found no hand in that frame).
def _valid(J: np.ndarray) -> np.ndarray:
    # True for every frame whose values are all real numbers.
    return np.isfinite(J).all(axis=(1, 2))


# BLV: how much each bone's length changes over the video. 0 = perfectly constant bones.
def blv(J: np.ndarray) -> float:
    """Bone-length variation: mean over the 20 bones of the std of its length over time."""
    # Bone lengths in every valid frame.
    L = bone_lengths(J[_valid(J)])
    # Standard deviation of each bone over time, averaged over the 20 bones.
    return float(np.mean(np.std(L, axis=0))) if len(L) > 1 else float("nan")


# BLE: how far the bone lengths are from the true lengths.
def ble(J: np.ndarray, true_lengths: np.ndarray) -> float:
    """Bone-length error: mean |length - true length| over bones and frames. true_lengths: (20,) or (T, 20)."""
    # Valid frames.
    m = _valid(J)
    # Bone lengths in those frames.
    L = bone_lengths(J[m])
    # True lengths: one value per bone, or one per bone per frame.
    tl = true_lengths if np.ndim(true_lengths) == 1 else np.asarray(true_lengths)[m]
    # Average absolute difference.
    return float(np.mean(np.abs(L - tl))) if len(L) else float("nan")


# MPJPE: average distance between predicted and true joints.
def mpjpe(J: np.ndarray, G: np.ndarray, root: int = 0) -> float:
    """Root-relative mean per-joint position error."""
    # Frames where both the prediction and the truth exist.
    m = _valid(J) & _valid(G)
    # Move the predicted hand so its wrist is at (0, 0, 0).
    a = J[m] - J[m][:, root:root + 1]
    # The same for the true hand (we compare the hand's shape and pose, not where it is).
    b = G[m] - G[m][:, root:root + 1]
    # Distance per joint, averaged.
    return float(np.mean(np.linalg.norm(a - b, axis=-1))) if m.any() else float("nan")


# Procrustes: the best rotation, scale and shift that lay hand a on top of hand b.
def procrustes_align(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Similarity-align a (21,3) to b (21,3) (rotation, scale, translation)."""
    # Centre of each hand.
    ma, mb = a.mean(0), b.mean(0)
    # Move both hands to their centres.
    A, B = a - ma, b - mb
    # SVD of the cross-covariance matrix gives the best rotation.
    U, S, Vt = np.linalg.svd(A.T @ B)
    # Identity matrix.
    D = np.eye(3)
    # Make sure the result is a rotation, not a mirror image.
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    # The best rotation.
    R = U @ D @ Vt
    # The best scale.
    s = np.trace(np.diag(S) @ D) / max((A ** 2).sum(), 1e-12)
    # Rotate, scale and move hand a onto hand b.
    return s * A @ R + mb


# PA-MPJPE: joint error after Procrustes alignment, so only the shape error is left.
def pa_mpjpe(J: np.ndarray, G: np.ndarray) -> float:
    """MPJPE after per-frame Procrustes alignment (shape error only)."""
    # Frames where both exist.
    m = _valid(J) & _valid(G)
    # Align every frame on its own, then measure the joint error.
    errs = [np.mean(np.linalg.norm(procrustes_align(a, b) - b, axis=-1)) for a, b in zip(J[m], G[m])]
    # Average over the frames.
    return float(np.mean(errs)) if errs else float("nan")


# Where the hand is: error of the wrist position in 3D.
def root_error(J: np.ndarray, G: np.ndarray, root: int = 0) -> float:
    """Absolute error of the root (wrist) position: where the hand is in 3D."""
    # Frames where both exist.
    m = _valid(J) & _valid(G)
    # Distance between predicted and true wrist, averaged.
    return float(np.mean(np.linalg.norm(J[m, root] - G[m, root], axis=-1))) if m.any() else float("nan")


# Error of the wrist depth (z) only.
def depth_error(J: np.ndarray, G: np.ndarray, root: int = 0) -> float:
    """Absolute error of the wrist depth (z) only."""
    # Frames where both exist.
    m = _valid(J) & _valid(G)
    # Absolute difference of the z values, averaged.
    return float(np.mean(np.abs(J[m, root, 2] - G[m, root, 2]))) if m.any() else float("nan")


# Acceleration error: jitter compared with the true motion.
def accel_error(J: np.ndarray, G: np.ndarray) -> float:
    """Acceleration error (mm/frame^2): jitter relative to the true motion, on runs of 3 valid frames."""
    # Frames where both exist.
    m = _valid(J) & _valid(G)
    # Need 3 valid frames in a row.
    ok = m[:-2] & m[1:-1] & m[2:]
    # None?
    if not ok.any():
        # Then no value.
        return float("nan")
    # Acceleration = change of speed over 3 frames: x(t+1) - 2 x(t) + x(t-1).
    aj = J[2:] - 2 * J[1:-1] + J[:-2]
    # The true hand's acceleration.
    ag = G[2:] - 2 * G[1:-1] + G[:-2]
    # Difference between the two, averaged. A shaking hand has accelerations the true hand does not have.
    return float(np.mean(np.linalg.norm(aj[ok] - ag[ok], axis=-1)))


# Jitter without ground truth (e.g. the webcam demo): just the size of the acceleration.
def jitter(J: np.ndarray) -> float:
    """Mean acceleration magnitude (mm/frame^2), when no ground truth exists (e.g. webcam)."""
    # Valid frames.
    m = _valid(J)
    # Need 3 valid frames in a row.
    ok = m[:-2] & m[1:-1] & m[2:]
    # None?
    if not ok.any():
        # Then no value.
        return float("nan")
    # Acceleration of every joint.
    a = J[2:] - 2 * J[1:-1] + J[:-2]
    # Average size.
    return float(np.mean(np.linalg.norm(a[ok], axis=-1)))


# Fraction of frames with an impossible finger bend.
def angle_violation_rate(J: np.ndarray, hand: str) -> float:
    # Valid frames.
    m = _valid(J)
    # None?
    if not m.any():
        # Then no value.
        return float("nan")
    # Check every frame and average the True / False results.
    return float(np.mean([angle_violation(j, hand) for j in J[m]]))


# Fraction of frames in which the hand was lost.
def tracking_loss(J: np.ndarray) -> float:
    # 1 - fraction of valid frames.
    return float(1.0 - _valid(J).mean()) if len(J) else float("nan")


# All metrics of one video in one dictionary.
def summarize(J: np.ndarray, G: np.ndarray | None = None, hand: str = "right",
              true_lengths: np.ndarray | None = None) -> dict[str, float]:
    # Metrics that need no ground truth.
    out = {"BLV": blv(J), "jitter": jitter(J), "angle_viol": angle_violation_rate(J, hand),
           "track_loss": tracking_loss(J)}
    # Ground truth available?
    if G is not None:
        # True bone lengths (from the ground truth unless given).
        tl = bone_lengths(G) if true_lengths is None else true_lengths
        # Add the metrics that compare with the truth.
        out.update({"BLE": ble(J, tl), "MPJPE": mpjpe(J, G), "PA_MPJPE": pa_mpjpe(J, G),
                    "RE": root_error(J, G), "depth_err": depth_error(J, G), "ACC": accel_error(J, G)})
    # Return the dictionary.
    return out
