"""Step 3: analytic kinematic fitting (bone-length consistency) and joint-angle limits.

Fitting, reduced to what determines the joint positions:

    p^_0 = p_0,    p^_i = p^_parent(i) + L_i (p_i - p_parent(i)) / ||p_i - p_parent(i)||

(a rotation chain along the bones cancels out of the positions: R R^T = I).
This module adds an exact fallback for zero-length bones and optional hinge
limits for the finger PIP and DIP joints.
"""
from __future__ import annotations

# numpy: maths on arrays.
import numpy as np

# The parent list and the template bone vectors, from skeleton.py.
from .skeleton import PARENTS, template_offsets


# The core of Option 1: every bone gets its fixed length, but keeps the direction MediaPipe saw.
def fit_bone_lengths(joints: np.ndarray, lengths: np.ndarray, hand: str = "right") -> np.ndarray:
    """Keep every observed bone direction, reset its length. joints (21, 3) mm -> (21, 3) mm.

    lengths: shape (21,), indexed by child joint (entry 0 unused).
    A degenerate bone (both joints at the same point) takes the template direction.
    """
    # The input joints as floating-point numbers (mm).
    P = np.asarray(joints, dtype=np.float64)
    # Output array of the same shape.
    out = np.empty_like(P)
    # The wrist stays where it is (it is the root of the hand).
    out[0] = P[0]
    # Template bone vectors (backup direction for a broken bone).
    tmpl = template_offsets(hand)
    # Go joint by joint from the wrist outwards, so a parent is always corrected before its child.
    for i in range(1, 21):
        # The parent of joint i.
        p = PARENTS[i]
        # Observed bone vector (from the filtered MediaPipe joints).
        v = P[i] - P[p]
        # Its observed length.
        n = np.linalg.norm(v)
        # A normal bone?
        if n > 1e-6:
            # Unit direction = vector / length (we keep only the direction).
            d = v / n
        # A bone of length 0 has no direction:
        else:
            # use the template's direction instead.
            d = tmpl[i] / np.linalg.norm(tmpl[i])
        # New joint = CORRECTED parent + fixed length x observed direction.
        # Bones can no longer stretch; but a wrong direction from MediaPipe is kept,
        # which is why Option 1's accuracy is limited by MediaPipe's directions.
        out[i] = out[p] + lengths[i] * d
    # Return the corrected hand.
    return out


# ---------------------------------------------------------------- angle limits
# Hinge joints of the four fingers: (joint, flex_min_deg, flex_max_deg).
# The joint index is the vertex where the bend happens; the bend is measured
# between bone (parent(j) -> j) and bone (j -> child(j)).
# Lower bounds allow the small passive hyper-extension real fingers have; they
# only stop clearly impossible backward bends.
# The PIP joint (middle joint of a finger) may bend from -15 to 110 degrees.
PIP_RANGE = (-15.0, 110.0)
# The DIP joint (joint nearest the fingertip) may bend from -25 to 90 degrees.
DIP_RANGE = (-25.0, 90.0)
# List of (joint, minimum angle, maximum angle).
HINGES = []
# Base knuckle (MCP) of the index, middle, ring and little finger.
for mcp in (5, 9, 13, 17):
    HINGES.append((mcp + 1, *PIP_RANGE))   # PIP
    HINGES.append((mcp + 2, *DIP_RANGE))   # DIP


# Direction pointing out of the palm, so we know which way counts as 'bending'.
def volar_normal(joints: np.ndarray, hand: str) -> np.ndarray:
    """Unit normal pointing out of the palm (the side fingers bend towards).

    In camera coordinates (x right, y down, z forward), for a right hand
    (p5 - p0) x (p17 - p0) points out of the palm; for a left hand it points out
    of the back, so it is flipped.
    """
    # The cross product of two palm vectors (wrist->index knuckle, wrist->little knuckle) is perpendicular to the palm.
    n = np.cross(joints[5] - joints[0], joints[17] - joints[0])
    # Left hand?
    if hand == "left":
        # Then the cross product points the other way, so flip it.
        n = -n
    # Its length.
    norm = np.linalg.norm(n)
    # Return it as a unit vector (fallback: towards the camera).
    return n / norm if norm > 1e-9 else np.array([0.0, 0.0, -1.0])


# Measure the bend angle at every PIP / DIP joint (positive = curling towards the palm).
def flexion_angles(joints: np.ndarray, hand: str) -> dict[int, float]:
    """Signed flexion angle (deg) at every hinge joint; positive = towards the palm."""
    # Palm direction.
    n = volar_normal(joints, hand)
    # Results: joint -> angle.
    out = {}
    # For every hinge joint:
    for j, _, _ in HINGES:
        # Direction of the bone coming into the joint.
        d = joints[j] - joints[PARENTS[j]]
        # Direction of the bone going out of the joint.
        c = joints[j + 1] - joints[j]
        # Make it length 1.
        d /= np.linalg.norm(d) + 1e-12
        # Make it length 1.
        c /= np.linalg.norm(c) + 1e-12
        # Bending direction = palm normal with its part along the incoming bone removed.
        m = n - np.dot(n, d) * d
        # Length 1.
        m /= np.linalg.norm(m) + 1e-12
        # Angle of the outgoing bone, measured from straight (d) towards the palm (m), in degrees.
        out[j] = float(np.degrees(np.arctan2(np.dot(c, m), np.dot(c, d))))
    # Return all angles.
    return out


# Option 1 R3: correct fingers that bend in an impossible way.
def apply_angle_limits(joints: np.ndarray, hand: str) -> np.ndarray:
    """Keep PIP/DIP flexion inside its natural range.

    For each hinge (wrist to tip order) the flexion angle is measured in the plane
    spanned by the parent bone and the volar normal. Only a joint outside its
    range is changed: its angle is clamped (any sideways part is kept), and the
    joints further out on that finger move rigidly with it. Bone lengths are
    preserved exactly.
    """
    # Copy, so the input is not changed.
    J = np.asarray(joints, dtype=np.float64).copy()
    # Palm direction.
    n = volar_normal(J, hand)
    # For every hinge, from the knuckle out to the tip:
    for j, lo, hi in HINGES:
        # The next joint along the finger.
        child = j + 1
        # Direction of the incoming bone.
        d = J[j] - J[PARENTS[j]]
        # Length 1.
        d /= np.linalg.norm(d) + 1e-12
        # Outgoing bone vector.
        c_vec = J[child] - J[j]
        # Its length (kept exactly).
        L = np.linalg.norm(c_vec)
        # A zero-length bone: nothing to correct.
        if L < 1e-9:
            continue
        # Outgoing direction (unit vector).
        c = c_vec / L
        # Bending direction perpendicular to the incoming bone.
        m = n - np.dot(n, d) * d
        # Its length.
        mn = np.linalg.norm(m)
        # Undefined (palm normal along the bone): skip.
        if mn < 1e-9:
            continue
        # Length 1.
        m /= mn
        # Parts of the outgoing direction: along the incoming bone (a) and towards the palm (b).
        a, b = np.dot(c, d), np.dot(c, m)
        # Current bend angle.
        phi = np.arctan2(b, a)
        # Clamp it into the allowed range.
        phi_c = np.clip(phi, np.radians(lo), np.radians(hi))
        # Is the angle already allowed?
        if phi_c == phi:
            continue                                  # inside the natural range: untouched
        side = c - a * d - b * m                      # sideways part is kept as it was
        # How much of the direction lies in the bending plane (so the total stays length 1).
        in_plane = np.sqrt(max(1.0 - float(np.dot(side, side)), 0.0))
        # New direction = the clamped angle in the bending plane + the unchanged sideways part.
        new_c = in_plane * (np.cos(phi_c) * d + np.sin(phi_c) * m) + side
        # place the child on the clamped direction; the joints further out on this
        # finger keep their bone vectors and are re-attached to their moved parent
        # The fingertip joint of this finger (4, 8, 12, 16 or 20).
        tip = ((j - 1) // 4) * 4 + 4
        # Copy of the joints before anything moves.
        old = J.copy()
        # Put the child joint on the new direction, at the same distance.
        J[child] = J[j] + L * new_c
        # Every joint further out on the finger:
        for k in range(child + 1, tip + 1):
            # keeps its old bone vector, attached to its moved parent (the rest of the finger moves rigidly).
            J[k] = J[k - 1] + (old[k] - old[k - 1])
    # Return the corrected hand.
    return J


# Is any finger joint outside its range? (used to count violations)
def angle_violation(joints: np.ndarray, hand: str, tol_deg: float = 1e-6) -> bool:
    """True if any hinge joint is outside its natural range."""
    # Bend angles.
    ang = flexion_angles(joints, hand)
    # True if any angle is below its minimum or above its maximum.
    return any(not (lo - tol_deg <= ang[j] <= hi + tol_deg) for j, lo, hi in HINGES)
