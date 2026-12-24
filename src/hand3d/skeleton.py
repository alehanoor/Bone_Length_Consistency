"""Hand skeleton definition (MediaPipe joint order) and the T-pose template.

Joint order: 0 wrist; thumb 1-4 (CMC, MCP, IP, tip); index 5-8; middle 9-12;
ring 13-16; little 17-20 (MCP, PIP, DIP, tip for the four fingers).
"""
# Lets type hints name a class before it is defined.
from __future__ import annotations

# numpy: maths on arrays.
import numpy as np

# parent of every joint (-1 = root)
# For example: joint 2's parent is joint 1; joint 5's parent is joint 0 (the wrist).
PARENTS = np.array([-1, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19], dtype=np.int64)

# (parent, child) for the 20 bones, in wrist-to-tip processing order
# Gives [(0,1), (1,2), (2,3), (3,4), (0,5), ...].
BONES = [(int(PARENTS[i]), i) for i in range(1, 21)]

# The joint numbers of each finger, from the base to the fingertip.
FINGERS = {
    "thumb": [1, 2, 3, 4],
    "index": [5, 6, 7, 8],
    "middle": [9, 10, 11, 12],
    "ring": [13, 14, 15, 16],
    "little": [17, 18, 19, 20],
}

# Reference T-pose of a right hand in metres. The left hand is the mirror image in x.
# One row per joint (x, y, z). The distances between joints give Option 1's fixed bone lengths.
T_POSE_RIGHT_M = np.array([
    [-0.02595, 0.06265, 0.41732], [0.00847, 0.04871, 0.40428], [0.03403, 0.03013, 0.39708],
    [0.05351, 0.01319, 0.39067], [0.07019, 0.00254, 0.38395], [0.00878, -0.01654, 0.40363],
    [0.02045, -0.04747, 0.39351], [0.02706, -0.06726, 0.38524], [0.03228, -0.08453, 0.37936],
    [-0.01186, -0.02177, 0.40318], [-0.0078, -0.06011, 0.39418], [-0.00459, -0.08429, 0.3865],
    [-0.00211, -0.1045, 0.38103], [-0.03104, -0.01774, 0.40127], [-0.03142, -0.05225, 0.39213],
    [-0.03035, -0.07459, 0.38543], [-0.02857, -0.0938, 0.38111], [-0.04925, -0.00732, 0.3982],
    [-0.05507, -0.0318, 0.38972], [-0.05726, -0.04833, 0.38559], [-0.05762, -0.06416, 0.38315],
], dtype=np.float64)


# The template hand in millimetres; mirrored for a left hand.
def template(hand: str = "right") -> np.ndarray:
    """T-pose joint positions in millimetres for 'right' or 'left'."""
    # Metres -> millimetres.
    t = T_POSE_RIGHT_M * 1000.0
    # Left hand?
    if hand == "left":
        # Copy, so the original template is not changed.
        t = t.copy()
        # Mirror: flip the sign of x.
        t[:, 0] = -t[:, 0]
    # Return the template.
    return t


# Every bone as a vector (child joint minus parent joint).
def template_offsets(hand: str = "right") -> np.ndarray:
    """Bone offset vectors child - parent of the template (mm); row 0 is zero."""
    # Template joints in mm.
    t = template(hand)
    # Array of zeros with the same shape.
    off = np.zeros_like(t)
    # Bone vector = joint position - its parent's position (the wrist has no parent, so row 0 stays 0).
    off[1:] = t[1:] - t[PARENTS[1:]]
    # Return the bone vectors.
    return off


# The fixed bone lengths that Option 1 enforces.
def template_bone_lengths() -> np.ndarray:
    """Fixed bone lengths in mm, indexed by child joint (shape 21, entry 0 is 0).

    Both hands use the same lengths.
    """
    # Length of every bone vector.
    return np.linalg.norm(template_offsets("right"), axis=1)


# Bone lengths of one particular person, from a single ruler measurement.
def scaled_bone_lengths(ref_wrist_to_middle_mcp_mm: float) -> np.ndarray:
    """Personalised lengths: template scaled so wrist->middle-MCP equals the user's ruler value."""
    # Template lengths.
    L = template_bone_lengths()
    # Scale every bone by (person's wrist-to-knuckle length / template's wrist-to-knuckle length).
    return L * (ref_wrist_to_middle_mcp_mm / L[9])


# Measures the 20 bone lengths of any hand (used for checks and plots).
def bone_lengths(joints: np.ndarray) -> np.ndarray:
    """Lengths of the 20 bones. joints: (..., 21, 3) -> (..., 20), ordered as BONES."""
    # As floating-point numbers.
    joints = np.asarray(joints, dtype=np.float64)
    # Joints 1-20 (every joint except the wrist is the end of a bone).
    child = joints[..., 1:, :]
    # The parent of each of those joints.
    parent = joints[..., PARENTS[1:], :]
    # Distance between child and parent = bone length.
    return np.linalg.norm(child - parent, axis=-1)


# Alternative: learn the person's bone lengths from the first 30 frames (median, so outliers do not matter).
class BoneLengthEstimator:
    """Estimate a user's bone lengths as the per-bone median over the first N frames.

    Feed it 3D joints (mm) of one hand; once `n_frames` are collected `lengths`
    (shape 21, indexed by child joint) is available.
    """

    # How many frames to collect.
    def __init__(self, n_frames: int = 30):
        # Frames collected so far.
        self.n_frames = n_frames
        # None until enough frames have been seen.
        self._samples: list[np.ndarray] = []
        self.lengths: np.ndarray | None = None

    # Called every frame with one hand's 3D joints.
    def update(self, joints_mm: np.ndarray) -> np.ndarray | None:
        # Still collecting?
        if self.lengths is None:
            # Add this frame's bone lengths.
            self._samples.append(bone_lengths(joints_mm))
            # Enough frames collected?
            if len(self._samples) >= self.n_frames:
                # Median of every bone over the collected frames.
                med = np.median(np.stack(self._samples), axis=0)
                # Put a 0 in front, so the list is indexed by child joint (like the template).
                self.lengths = np.concatenate([[0.0], med])
        # Return the lengths (None while still collecting).
        return self.lengths

    # Start collecting again.
    def reset(self) -> None:
        # Remove the collected frames.
        self._samples.clear()
        # No lengths any more.
        self.lengths = None
