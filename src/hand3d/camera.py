"""Pinhole camera intrinsics and (back-)projection."""
# Lets type hints name a class before it is defined.
from __future__ import annotations

# json: to save and load the calibration file.
import json
# math: tan and radians for the field-of-view formula.
import math
# dataclass writes the constructor for us; asdict turns the object into a dictionary.
from dataclasses import dataclass, asdict

# numpy: fast maths on whole arrays at once.
import numpy as np


# @dataclass: the six fields below become the constructor's arguments automatically.
@dataclass
# Pinhole camera model: focal lengths, image centre and image size.
class Intrinsics:
    # Focal length in pixels along x (how strongly the lens magnifies).
    fx: float
    # Focal length in pixels along y.
    fy: float
    # Principal point x: the pixel where the camera's optical axis hits the image (about the centre).
    cx: float
    # Principal point y.
    cy: float
    # Image width in pixels.
    width: int
    # Image height in pixels.
    height: int

    # classmethod: called on the class itself and returns a new camera object.
    @classmethod
    def from_fov(cls, width: int, height: int, hfov_deg: float = 60.0) -> "Intrinsics":
        """Rough intrinsics from the horizontal field of view (when no calibration exists)."""
        # focal length = half the image width / tan(half the viewing angle).
        f = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
        # Same focal length for x and y; the image centre is the principal point.
        return cls(f, f, width / 2.0, height / 2.0, width, height)

    @classmethod
    # Read a saved calibration from a JSON file.
    def load(cls, path: str) -> "Intrinsics":
        # Open the file as text.
        with open(path, "r", encoding="utf-8") as fh:
            # Parse the JSON into a Python dictionary.
            d = json.load(fh)
        # Take the six values and build the camera object from them.
        return cls(**{k: d[k] for k in ("fx", "fy", "cx", "cy", "width", "height")})

    # Write this calibration to a JSON file.
    def save(self, path: str) -> None:
        # Open the file for writing.
        with open(path, "w", encoding="utf-8") as fh:
            # Convert the object to a dictionary and write it (indent = readable file).
            json.dump(asdict(self), fh, indent=2)

    # The same camera at a different resolution: focal lengths and centre scale with the image.
    def scaled_to(self, width: int, height: int) -> "Intrinsics":
        # How much the width and the height change.
        sx, sy = width / self.width, height / self.height
        # Multiply every x value by sx and every y value by sy.
        return Intrinsics(self.fx * sx, self.fy * sy, self.cx * sx, self.cy * sy, width, height)

    # property: read like a variable (intr.f), not called like a function.
    @property
    def f(self) -> float:
        # Average of the two focal lengths.
        return 0.5 * (self.fx + self.fy)

    # Back-projection: pixel + depth -> 3D point (the inverse of u = fx X/Z + cx).
    def backproject(self, u: np.ndarray, v: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Pixels (u, v) with depth z (mm) -> camera coordinates (..., 3) in mm."""
        # Depth values as floating-point numbers.
        z = np.asarray(z, dtype=np.float64)
        # X = (u - cx) Z / fx: offset from the image centre, scaled by the depth.
        x = (np.asarray(u) - self.cx) * z / self.fx
        # Y = (v - cy) Z / fy.
        y = (np.asarray(v) - self.cy) * z / self.fy
        # Stack X, Y, Z as the last axis -> points of shape (..., 3).
        return np.stack([x, y, z], axis=-1)

    # Projection: 3D point -> pixel (used to draw the 3D skeleton on the image).
    def project(self, P: np.ndarray) -> np.ndarray:
        """Camera coordinates (..., 3) -> pixels (..., 2)."""
        # Points as floating-point numbers.
        P = np.asarray(P, dtype=np.float64)
        # Avoid dividing by zero for a point with depth 0.
        z = np.where(np.abs(P[..., 2]) < 1e-6, 1e-6, P[..., 2])
        # u = fx X/Z + cx and v = fy Y/Z + cy: the pinhole camera formula.
        return np.stack([self.fx * P[..., 0] / z + self.cx, self.fy * P[..., 1] / z + self.cy], axis=-1)
