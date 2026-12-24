"""Drawing helpers for the demos (OpenCV, BGR images)."""
# Lets type hints name a class before it is defined.
from __future__ import annotations

# deque: a list with a maximum length (old values fall out automatically).
from collections import deque

# OpenCV: drawing lines, circles and text.
import cv2
# numpy: arrays.
import numpy as np

# Camera model (to project 3D joints into the image).
from .camera import Intrinsics
# The bone list and the bone-length function.
from .skeleton import BONES, bone_lengths

# One colour per finger (OpenCV uses blue-green-red order).
FINGER_COLOURS = {  # BGR
    0: (60, 60, 230),    # thumb
    1: (40, 170, 250),   # index
    2: (80, 200, 80),    # middle
    3: (220, 160, 40),   # ring
    4: (200, 80, 200),   # little
}


# Which finger a joint belongs to (0 = thumb ... 4 = little).
def _finger(child: int) -> int:
    # Joints 1-4 -> 0, 5-8 -> 1, and so on.
    return (child - 1) // 4


# Draw a 2D skeleton on an image.
def draw_skeleton(img: np.ndarray, pts2d: np.ndarray, thickness: int = 3, label: str | None = None) -> None:
    # Round the points to whole pixels.
    p = np.round(pts2d).astype(int)
    # For every bone:
    for a, b in BONES:
        # draw a line in its finger's colour.
        cv2.line(img, tuple(p[a]), tuple(p[b]), FINGER_COLOURS[_finger(b)], thickness, cv2.LINE_AA)
    # For every joint:
    for q in p:
        # draw a small white dot.
        cv2.circle(img, tuple(q), thickness + 1, (250, 250, 250), -1, cv2.LINE_AA)
    # A label given ('left' / 'right')?
    if label:
        # Write it next to the wrist.
        cv2.putText(img, label, (int(p[0][0]) - 30, int(p[0][1]) + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 2, cv2.LINE_AA)


# Draw a 3D skeleton: project the 3D joints (mm) into the image with the camera model, then draw them.
def draw_3d(img: np.ndarray, joints_mm: np.ndarray, intr: Intrinsics, **kw) -> None:
    # Project, then draw.
    draw_skeleton(img, intr.project(joints_mm), **kw)


# Text with a black outline, readable on any background.
def put_text(img, text, org, scale=0.6, colour=(255, 255, 255)):
    # Thick black text first (the outline).
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    # Then thin coloured text on top.
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 1, cv2.LINE_AA)


# The rolling graph at the bottom of the live demo.
class BoneLengthPlot:
    """Rolling plot of one bone's length for several methods (e.g. raw vs fitted)."""

    # bone_index 5 = index finger, knuckle to middle joint; history = 150 frames shown; size in pixels; y range in mm.
    def __init__(self, bone_index: int = 5, history: int = 150, size=(640, 200), y_range=(0.0, 80.0)):
        self.bone_index = bone_index      # index into BONES (5 = index MCP->PIP)
        # Number of frames kept.
        self.history = history
        # Size of the graph image.
        self.size = size
        # Range of the y axis (mm).
        self.y_range = y_range
        # The values of each line ('raw MediaPipe', 'Option 1').
        self.series: dict[str, deque] = {}
        # The colour of each line.
        self.colours: dict[str, tuple] = {}

    # Add this frame's length of the chosen bone for one method.
    def add(self, name: str, joints_mm: np.ndarray | None, colour=(255, 255, 255)) -> None:
        # First value for this method?
        if name not in self.series:
            # Create its list (at most 150 values).
            self.series[name] = deque(maxlen=self.history)
            # Remember its colour.
            self.colours[name] = colour
        # The bone's length, or NaN if there is no hand.
        v = float(bone_lengths(joints_mm)[self.bone_index]) if joints_mm is not None else np.nan
        # Add it (the oldest value falls out when the list is full).
        self.series[name].append(v)

    # Draw the graph as an image.
    def render(self) -> np.ndarray:
        # Width and height.
        w, h = self.size
        # Dark grey background.
        img = np.full((h, w, 3), 28, np.uint8)
        # y-axis range.
        lo, hi = self.y_range
        # Five horizontal grid lines:
        for y in np.linspace(lo, hi, 5):
            # y value -> pixel row.
            yy = int(h - 20 - (y - lo) / (hi - lo) * (h - 40))
            # Draw the grid line.
            cv2.line(img, (40, yy), (w - 10, yy), (60, 60, 60), 1)
            # Write its value on the left.
            cv2.putText(img, f"{y:.0f}", (4, yy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (160, 160, 160), 1)
        # For every method:
        for k, (name, s) in enumerate(self.series.items()):
            # Its values as an array.
            vals = np.array(s, dtype=float)
            # Pixel points of its line.
            pts = []
            # For every value:
            for i, v in enumerate(vals):
                # Skip missing values (no hand).
                if np.isfinite(v):
                    # Frame number -> pixel column.
                    x = int(40 + i / max(self.history - 1, 1) * (w - 50))
                    # Length -> pixel row (clipped to the graph).
                    y = int(h - 20 - (np.clip(v, lo, hi) - lo) / (hi - lo) * (h - 40))
                    # Add the point.
                    pts.append((x, y))
            # At least two points?
            if len(pts) > 1:
                # Draw the line.
                cv2.polylines(img, [np.array(pts)], False, self.colours[name], 2, cv2.LINE_AA)
            # Its valid values.
            finite = vals[np.isfinite(vals)]
            # Standard deviation: how much this bone length moves (0 = constant).
            sd = f" sd {finite.std():.1f} mm" if finite.size > 2 else ""
            # Legend at the top: name and standard deviation.
            cv2.putText(img, f"{name}{sd}", (50 + 220 * k, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        self.colours[name], 1, cv2.LINE_AA)
        # Axis title.
        cv2.putText(img, "index-finger bone length (mm)", (w - 250, h - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (160, 160, 160), 1)
        # Return the graph image.
        return img
