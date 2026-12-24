"""Step 1 of the algorithm: lift MediaPipe landmarks to absolute 3D (mm).

MediaPipe gives normalised landmarks (x, y in [0, 1], z relative to the wrist,
roughly at the scale of x). With one absolute depth at the wrist (Z_w) and the
user's wrist-to-middle-knuckle length L_ref:

    s   = L_ref / || m_0 - m_9 ||          (m = normalised landmarks)
    Z_i = Z_w + s * z_i
    X_i = (u_i - c_x) Z_i / f_x,   Y_i = (v_i - c_y) Z_i / f_y
"""
# Lets type hints name a class before it is defined.
from __future__ import annotations

# numpy: maths on arrays.
import numpy as np

# Camera model (used for back-projection).
from .camera import Intrinsics


# How many millimetres one MediaPipe unit is, for this hand in this frame.
def scale_factor(lm_norm: np.ndarray, ref_mm: float) -> float:
    """mm per normalised unit, from the wrist (0) to middle-MCP (9) distance ."""
    # Distance from the wrist (joint 0) to the middle-finger knuckle (joint 9), in MediaPipe units.
    d = float(np.linalg.norm(lm_norm[0] - lm_norm[9]))
    # Known real length (85 mm by default) / measured length = mm per unit (0 if the hand is degenerate).
    return ref_mm / d if d > 1e-7 else 0.0


# Depth of every joint = wrist depth + the joint's relative depth converted to mm.
def joint_depths(lm_norm: np.ndarray, wrist_depth_mm: float, ref_mm: float) -> np.ndarray:
    """Absolute depth (mm) of all 21 joints."""
    # lm_norm[:, 2] is MediaPipe's z (relative to the wrist); times the scale it becomes mm.
    return wrist_depth_mm + lm_norm[:, 2] * scale_factor(lm_norm, ref_mm)


# Turn every joint into a 3D point (mm) from its pixel position and its depth.
def lift(lm_norm: np.ndarray, depths_mm: np.ndarray, intr: Intrinsics) -> np.ndarray:
    """Back-project normalised landmarks with per-joint depths -> (21, 3) camera coordinates in mm."""
    # MediaPipe x is a fraction of the image width -> pixel column u.
    u = lm_norm[:, 0] * intr.width
    # MediaPipe y is a fraction of the image height -> pixel row v.
    v = lm_norm[:, 1] * intr.height
    # Back-project every joint: X = (u - cx) Z / fx, Y = (v - cy) Z / fy.
    return intr.backproject(u, v, depths_mm)


# Keeps the wrist depth steady over time (raw depth readings are noisy or missing).
class WristDepthSmoother:
    """Wrist depth with hole handling and temporal smoothing:

    invalid reading -> previous value (or `initial_mm` on the very first frame);
    Z_w <- 0.8 Z_w + 0.2 Z_new.
    """

    # keep = 0.8: 80% old value + 20% new reading. initial_mm: guess for the first frame (40 cm).
    def __init__(self, keep: float = 0.8, initial_mm: float = 400.0):
        # Store the smoothing weight.
        self.keep = keep
        # Store the starting guess.
        self.initial_mm = initial_mm
        # Current smoothed depth (None until the first frame).
        self.value: float | None = None

    # Called once per frame with the new depth reading in mm.
    def update(self, reading_mm: float | None) -> float:
        # Is the reading bad (missing, NaN, or not positive)?
        if reading_mm is None or not np.isfinite(reading_mm) or reading_mm <= 0:
            # Then reuse the last good value, or the starting guess on the very first frame.
            reading_mm = self.value if self.value is not None else self.initial_mm
        # First frame: nothing to smooth with yet.
        if self.value is None:
            # Take the reading as it is.
            self.value = float(reading_mm)
        # Every later frame:
        else:
            # Exponential moving average: new = 0.8 x old + 0.2 x reading (removes flicker).
            self.value = self.keep * self.value + (1.0 - self.keep) * float(reading_mm)
        # Return the smoothed wrist depth (mm).
        return self.value

    # Forget the history (new video, or the hand was lost).
    def reset(self) -> None:
        # The next frame starts fresh.
        self.value = None
