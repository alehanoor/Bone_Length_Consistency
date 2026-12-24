"""hand3d: bone-length-consistent 3D hand tracking.

Analytic kinematic algorithm (Option 1, Aleha's part) in small, testable modules,
with a switchable wrist-depth source:

    A  SensorDepth      - depth camera / recorded depth map (original setup)
    B  FoundationDepth  - monocular metric depth foundation model (webcam)
    C  GeometryDepth    - hand-size geometry, no extra model (webcam)
"""

# Make the most-used names available directly as 'from hand3d import ...'.
from .skeleton import PARENTS, BONES, template_bone_lengths, scaled_bone_lengths, bone_lengths
# The camera model.
from .camera import Intrinsics
# The full tracker and its settings.
from .pipeline import HandTracker, TrackerConfig

# The names that 'from hand3d import *' exports.
__all__ = [
    "PARENTS", "BONES", "template_bone_lengths", "scaled_bone_lengths", "bone_lengths",
    "Intrinsics", "HandTracker", "TrackerConfig",
]
