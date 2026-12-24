"""Wrist-depth sources. Each returns the absolute wrist depth in mm (or None).

A  SensorDepth      - read a depth map (RealSense live or a dataset's recorded depth)
B  FoundationDepth  - monocular metric depth foundation model on the RGB frame
C  GeometryDepth    - pinhole similar triangles with the known wrist-to-middle-knuckle length
"""
# Lets type hints name a class before it is defined.
from __future__ import annotations

# numpy: maths on arrays.
import numpy as np

# Camera model.
from .camera import Intrinsics


# Pixel offsets tried in this order (first non-zero wins)
# The pixel itself, then the pixels around it.
_NEIGHBOURS = [(0, 0), (0, -1), (1, 0), (0, 1), (-1, 0), (-1, -1), (1, 1), (-1, 1), (1, -1), (0, 2)]


# Read the depth (mm) at one pixel of a depth map.
def sample_depth(depth_mm: np.ndarray, u: float, v: float, mode: str = "first_nonzero", radius: int = 3) -> float | None:
    """Depth at pixel (u, v) of a depth map in mm. 'first_nonzero' = first valid neighbour, 'median' = patch median."""
    # Size of the depth map.
    h, w = depth_mm.shape[:2]
    # Pixel position as whole numbers.
    ui, vi = int(u), int(v)
    # Mode 1: first valid pixel nearby (depth cameras have holes with value 0).
    if mode == "first_nonzero":
        # Try the offsets in order.
        for du, dv in _NEIGHBOURS:
            # Neighbouring pixel.
            x, y = ui + du, vi + dv
            # Inside the image?
            if 0 <= x < w and 0 <= y < h:
                # Its depth.
                z = float(depth_mm[y, x])
                # A valid depth?
                if z > 0 and np.isfinite(z):
                    # Use it.
                    return z
        # No valid pixel found.
        return None
    # Mode 2: a small square patch around the pixel (x range).
    x0, x1 = max(ui - radius, 0), min(ui + radius + 1, w)
    # The y range of the patch.
    y0, y1 = max(vi - radius, 0), min(vi + radius + 1, h)
    # Patch completely outside the image?
    if x0 >= x1 or y0 >= y1:
        # No depth.
        return None
    # All depths in the patch as one list.
    patch = depth_mm[y0:y1, x0:x1].astype(np.float64).ravel()
    # Keep only valid depths.
    patch = patch[(patch > 0) & np.isfinite(patch)]
    # Median of the patch (robust to noise), or None if nothing is valid.
    return float(np.median(patch)) if patch.size else None


# Source A: a real depth camera (or a dataset's recorded depth).
class SensorDepth:
    """A: wrist depth read from an aligned depth map (mm)."""

    # Name used in the printouts.
    name = "A_sensor"

    # Which sampling mode to use.
    def __init__(self, mode: str = "first_nonzero"):
        # Store it.
        self.mode = mode

    # Called every frame: return the wrist depth in mm.
    def __call__(self, lm_norm: np.ndarray, intr: Intrinsics, rgb: np.ndarray | None = None,
                 depth_mm: np.ndarray | None = None, **_) -> float | None:
        # No depth map given?
        if depth_mm is None:
            # Then no reading.
            return None
        # The wrist is landmark 0; convert it to pixels and read the depth there.
        return sample_depth(depth_mm, lm_norm[0, 0] * intr.width, lm_norm[0, 1] * intr.height, self.mode)


# Source C (webcam default): estimate the depth from the hand's size in the image.
class GeometryDepth:
    """C: Z_w ~= f * L_ref / l_px, l_px = wrist-to-middle-MCP length in pixels (z included to reduce tilt error)."""

    # Name used in the printouts.
    name = "C_geometry"

    # ref_mm = real wrist-to-knuckle length (85 mm); use_z = also use MediaPipe's z.
    def __init__(self, ref_mm: float = 85.0, use_z: bool = True):
        # Store the real length.
        self.ref_mm = ref_mm
        # Store the option.
        self.use_z = use_z

    # Called every frame: return the wrist depth in mm.
    def __call__(self, lm_norm: np.ndarray, intr: Intrinsics, rgb: np.ndarray | None = None,
                 depth_mm: np.ndarray | None = None, **_) -> float | None:
        # Vector from the middle-finger knuckle (9) to the wrist (0), in normalised units.
        d = lm_norm[0] - lm_norm[9]
        # Its depth part in pixels (MediaPipe's z has about the scale of x), so a tilted hand still measures right.
        dz = d[2] * intr.width if self.use_z else 0.0
        # Length of that vector in pixels.
        l_px = float(np.sqrt((d[0] * intr.width) ** 2 + (d[1] * intr.height) ** 2 + dz ** 2))
        # Length almost 0?
        if l_px < 1e-6:
            # Then no estimate.
            return None
        # Similar triangles: depth = focal length x real length / length in pixels. Farther away = smaller in the image.
        return intr.f * self.ref_mm / l_px


# Source B: a pretrained network that estimates depth from a single colour image.
class FoundationDepth:
    """B: monocular metric depth from a pretrained foundation model (no training).

    Default model: Depth Anything V2 Metric (indoor, small) via Hugging Face transformers.
    The depth map of a frame is cached, so two hands in one frame cost one inference.
    `every_n` > 1 reuses the last depth map for that many frames (faster live demo).
    """

    # Name used in the printouts.
    name = "B_foundation"
    # The network used: Depth Anything V2, metric, indoor, small.
    DEFAULT_MODEL = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"

    # every_n = run the network only every n frames (faster); max_side = resize the image first.
    def __init__(self, model_id: str = DEFAULT_MODEL, device: str | None = None, every_n: int = 1,
                 max_side: int = 518, patch_radius: int = 4):
        # Which network.
        self.model_id = model_id
        # CPU or GPU (chosen automatically if None).
        self.device = device
        # Run every n frames (at least 1).
        self.every_n = max(1, int(every_n))
        # Largest image side given to the network.
        self.max_side = max_side
        # Radius of the patch used for the median.
        self.patch_radius = patch_radius
        # The network, loaded only when first needed.
        self._model = None
        # Its image preprocessor.
        self._processor = None
        # Number of the last frame processed.
        self._last_frame_id = None
        # The last depth map (mm).
        self._depth_mm: np.ndarray | None = None
        # Counter for every_n.
        self._count = 0

    # Load the network (only the first time).
    def _load(self):
        # PyTorch.
        import torch
        # Hugging Face loaders for the model and its preprocessing.
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        # No device chosen?
        if self.device is None:
            # Use the GPU if there is one, otherwise the CPU.
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # Download / load the preprocessor.
        self._processor = AutoImageProcessor.from_pretrained(self.model_id)
        # Download / load the network and switch it to inference mode.
        self._model = AutoModelForDepthEstimation.from_pretrained(self.model_id).to(self.device).eval()

    # Depth of every pixel of the frame, in mm.
    def depth_map(self, rgb: np.ndarray) -> np.ndarray:
        """Predicted metric depth (mm) at the frame's resolution."""
        # PyTorch.
        import torch
        # OpenCV, for resizing.
        import cv2
        # Network not loaded yet?
        if self._model is None:
            # Load it.
            self._load()
        # Frame size.
        h, w = rgb.shape[:2]
        # Shrink factor so the longest side is at most max_side.
        s = min(1.0, self.max_side / max(h, w))
        # Shrink the image (smaller = faster).
        small = cv2.resize(rgb, (int(w * s), int(h * s))) if s < 1.0 else rgb
        # Prepare the image as the network expects it.
        inputs = self._processor(images=small, return_tensors="pt").to(self.device)
        # No gradients needed (we only run the network).
        with torch.no_grad():
            pred = self._model(**inputs).predicted_depth  # metres, (1, h', w')
        # Resize the depth map back to the full frame size.
        pred = torch.nn.functional.interpolate(pred[:, None], size=(h, w), mode="bilinear", align_corners=False)
        # Metres -> millimetres.
        return pred[0, 0].float().cpu().numpy() * 1000.0

    # Called every frame: return the wrist depth in mm.
    def __call__(self, lm_norm: np.ndarray, intr: Intrinsics, rgb: np.ndarray | None = None,
                 depth_mm: np.ndarray | None = None, frame_id: int | None = None) -> float | None:
        # No image?
        if rgb is None:
            # Then no reading.
            return None
        # A new frame?
        if frame_id is None or frame_id != self._last_frame_id:
            # Run the network on every n-th frame (otherwise reuse the last depth map).
            if self._depth_mm is None or self._count % self.every_n == 0:
                # Predict the depth map.
                self._depth_mm = self.depth_map(rgb)
            # Count the frame.
            self._count += 1
            # Remember the frame number.
            self._last_frame_id = frame_id
        # Wrist pixel -> median depth of a small patch around it.
        return sample_depth(self._depth_mm, lm_norm[0, 0] * intr.width, lm_norm[0, 1] * intr.height,
                            mode="median", radius=self.patch_radius)


# Create a depth source from its name (used by the demo's --depth option).
def make_depth_source(name: str, ref_mm: float = 85.0, **kw):
    # Ignore upper / lower case.
    name = name.lower()
    # 'a' or 'sensor'?
    if name in ("a", "sensor"):
        # Depth camera.
        return SensorDepth(**kw)
    # 'b' or 'foundation'?
    if name in ("b", "foundation"):
        # Depth network.
        return FoundationDepth(**kw)
    # 'c' or 'geometry'?
    if name in ("c", "geometry"):
        # Hand-size geometry.
        return GeometryDepth(ref_mm=ref_mm, **kw)
    # Any other name is an error.
    raise ValueError(f"unknown depth source {name!r} (use A/sensor, B/foundation or C/geometry)")
