"""The full tracker: detection -> wrist depth -> lifting -> filtering -> kinematic fitting.

One call produces all experiment stages at once (Table 1 of the proposal):
    R0 raw       plain MediaPipe lifted to 3D (no filtering)
    R1 filtered  + adaptive low-pass and Kalman filter
    R2 fitted    + analytic kinematic fitting (template bone lengths)
    R3 improved  + personalised bone lengths and joint-angle limits
"""
# Lets type hints name a class before it is defined.
from __future__ import annotations

# dataclass: a class that mainly stores settings / results; field: default value made fresh per object.
from dataclasses import dataclass, field

# numpy: maths on arrays.
import numpy as np

# Camera model.
from .camera import Intrinsics
# Step 2: the two filters.
from .filters import AdaptiveLowPass, ConstantVelocityKalman
# Step 3: bone-length fitting and joint-angle limits.
from .kinematics import apply_angle_limits, fit_bone_lengths
# Step 1: wrist-depth smoothing and lifting to 3D.
from .lifting import WristDepthSmoother, joint_depths, lift
# Bone-length sources: template, ruler-scaled, or learned (median).
from .skeleton import BoneLengthEstimator, scaled_bone_lengths, template_bone_lengths


# All settings of the tracker in one place.
@dataclass
# The defaults below are the settings of the main Option 1 result.
class TrackerConfig:
    ref_mm: float = 85.0                 # user's wrist-to-middle-knuckle length (ruler)
    # Use the adaptive low-pass filter?
    lowpass: bool = True
    kalman: str | None = "k1"            # "k1", "k2" or None
    personal_lengths: str = "ruler"      # R3 only: "ruler", "median" or "template"
    # Frames used when learning the bone lengths with the median.
    median_frames: int = 30
    angle_limits: bool = True            # R3 only
    lost_reset_frames: int = 5           # reset a hand's filters after this many missing frames
    # Time between frames when no timestamps are given (30 fps).
    default_dt: float = 1.0 / 30.0


# Everything the tracker returns for one hand in one frame.
@dataclass
class HandResult:
    # 'left' or 'right'.
    hand: str
    # MediaPipe's confidence for this hand.
    score: float
    # MediaPipe's raw normalised landmarks.
    lm_norm: np.ndarray
    # Smoothed wrist depth used in this frame (mm).
    wrist_depth_mm: float
    raw: np.ndarray        # R0 (21, 3) mm
    filtered: np.ndarray   # R1
    fitted: np.ndarray     # R2
    improved: np.ndarray   # R3

    # Get one stage by its name, e.g. r.stage('R2').
    def stage(self, name: str) -> np.ndarray:
        # Look the name up in a small dictionary.
        return {"R0": self.raw, "R1": self.filtered, "R2": self.fitted, "R3": self.improved}[name]


# What the tracker remembers about one hand between frames.
@dataclass
class _HandState:
    # Wrist-depth smoother of this hand.
    wrist: WristDepthSmoother = field(default_factory=WristDepthSmoother)
    # Low-pass filter of this hand.
    lowpass: AdaptiveLowPass = field(default_factory=AdaptiveLowPass)
    # Kalman filter of this hand (None = switched off).
    kalman: ConstantVelocityKalman | None = None
    # Median bone-length estimator (only for personal_lengths = 'median').
    lengths: BoneLengthEstimator | None = None
    # Time of the previous frame (to compute dt).
    last_t: float | None = None
    # How many frames in a row this hand has been missing.
    missing: int = 0


# The whole Option 1 algorithm. One HandTracker runs on a video, frame by frame.
class HandTracker:
    # intr = camera, depth_source = where the wrist depth comes from, detector = MediaPipe.
    def __init__(self, intr: Intrinsics, depth_source, cfg: TrackerConfig | None = None, detector=None):
        # Store the camera model.
        self.intr = intr
        # Store the depth source (sensor, foundation model or geometry).
        self.depth_source = depth_source
        # Store the settings (default settings if none are given).
        self.cfg = cfg or TrackerConfig()
        # Store the detector.
        self.detector = detector
        # Fixed template bone lengths (used for R2, the main Option 1).
        self.template_lengths = template_bone_lengths()
        # Memory per hand ('left' / 'right'), created when that hand first appears.
        self._states: dict[str, _HandState] = {}
        # Frame counter.
        self._frame = 0

    # ------------------------------------------------------------------ state
    # Get this hand's memory, creating it the first time the hand is seen.
    def _state(self, hand: str) -> _HandState:
        # First time we see this hand?
        if hand not in self._states:
            # Fresh memory.
            st = _HandState()
            # Kalman setting 1?
            if self.cfg.kalman == "k1":
                # Create the Kalman filter with setting 1.
                st.kalman = ConstantVelocityKalman(**ConstantVelocityKalman.SETTING1)
            # Kalman setting 2?
            elif self.cfg.kalman == "k2":
                # Create it with setting 2.
                st.kalman = ConstantVelocityKalman(**ConstantVelocityKalman.SETTING2)
            # Learning bone lengths from the video?
            if self.cfg.personal_lengths == "median":
                # Create the median estimator.
                st.lengths = BoneLengthEstimator(self.cfg.median_frames)
            # Remember this hand's memory.
            self._states[hand] = st
        # Return it.
        return self._states[hand]

    # Forget all hands (key 'r' in the demo).
    def reset(self) -> None:
        # Delete all memories.
        self._states.clear()

    # Which bone lengths R3 uses.
    def _lengths_r3(self, st: _HandState, filtered: np.ndarray) -> np.ndarray:
        # The chosen mode.
        mode = self.cfg.personal_lengths
        # Ruler mode:
        if mode == "ruler":
            # template scaled to the person's measured wrist-to-knuckle length.
            return scaled_bone_lengths(self.cfg.ref_mm)
        # Median mode:
        if mode == "median" and st.lengths is not None:
            # add this frame and get the learned lengths.
            est = st.lengths.update(filtered)
            # Until 30 frames are collected, use the template.
            return est if est is not None else self.template_lengths
        # Otherwise: the template.
        return self.template_lengths

    # ------------------------------------------------------------------ main
    # Process ONE video frame. Returns a dictionary {'left'/'right': HandResult}.
    def process(self, rgb: np.ndarray, depth_mm: np.ndarray | None = None, t: float | None = None,
                detections=None) -> dict[str, HandResult]:
        """rgb: HxWx3 RGB uint8. depth_mm: aligned depth map (source A only). t: time in seconds."""
        # Detections not given from outside?
        if detections is None:
            # No detector either?
            if self.detector is None:
                # Then we cannot do anything.
                raise ValueError("no detector given and no detections passed")
            # Run MediaPipe on the frame (time in milliseconds for VIDEO mode).
            detections = self.detector(rgb, None if t is None else int(t * 1000))
        # Count the frame.
        self._frame += 1
        # Results of this frame.
        results: dict[str, HandResult] = {}
        # Hands seen in this frame.
        seen = set()
        # For every detected hand:
        for hand, score, lm in detections:
            # Mark it as seen.
            seen.add(hand)
            # Run the per-hand algorithm.
            results[hand] = self._process_hand(hand, score, lm, rgb, depth_mm, t)
        # For every hand we remember:
        for hand, st in list(self._states.items()):
            # Not seen in this frame?
            if hand not in seen:
                # Count one more missing frame.
                st.missing += 1
                # Missing for more than 5 frames?
                if st.missing > self.cfg.lost_reset_frames:
                    # Forget it, so it restarts cleanly when it comes back.
                    del self._states[hand]
        # Return the results.
        return results

    # The algorithm for one hand in one frame.
    def _process_hand(self, hand, score, lm, rgb, depth_mm, t) -> HandResult:
        # Short names for the settings and the camera.
        cfg, intr = self.cfg, self.intr
        # This hand's memory.
        st = self._state(hand)
        # The hand is visible, so reset the missing counter.
        st.missing = 0
        # Time since the previous frame (default 1/30 s; at least 1 ms).
        dt = cfg.default_dt if (t is None or st.last_t is None) else max(t - st.last_t, 1e-3)
        # Remember the time for the next frame.
        st.last_t = t

        # Data the depth source may need: the image and, for a sensor, the depth map.
        kw = dict(rgb=rgb, depth_mm=depth_mm)
        # The foundation model also needs the frame number, so it runs once per frame.
        if getattr(self.depth_source, "name", "") == "B_foundation":
            # Add the frame number.
            kw["frame_id"] = self._frame
        # Absolute wrist depth in mm from the chosen source.
        reading = self.depth_source(lm, intr, **kw)
        # Smooth it: 0.8 x old + 0.2 x new.
        zw = st.wrist.update(reading)

        # R0: no filtering at all (raw reading, falling back to the smoothed value when invalid)
        # Raw depth reading if it is valid, otherwise the smoothed value.
        z_raw = reading if (reading is not None and np.isfinite(reading) and reading > 0) else zw
        # Depth of every joint, then back-project -> R0 (no smoothing at all).
        raw = lift(lm, joint_depths(lm, z_raw, cfg.ref_mm), intr)

        # R1: adaptive low-pass on (x, y, depth in metres), lift, then Kalman (mm)
        # Joint depths from the smoothed wrist depth.
        depths = joint_depths(lm, zw, cfg.ref_mm)
        # The signal to filter: x, y (normalised) and depth (metres), for all 21 joints.
        sig = np.column_stack([lm[:, 0], lm[:, 1], depths / 1000.0])
        # Low-pass switched on?
        if cfg.lowpass:
            # Filter the signal.
            sig = st.lowpass(sig)
        # Filtered x, y with MediaPipe's original relative z.
        lm_f = np.column_stack([sig[:, 0], sig[:, 1], lm[:, 2]])
        # Back-project with the filtered depths (metres -> mm).
        filtered = lift(lm_f, sig[:, 2] * 1000.0, intr)
        # Kalman switched on?
        if st.kalman is not None:
            # Kalman-filter all 63 coordinates -> R1.
            filtered = st.kalman.step(filtered, dt)

        # R2: analytic fitting with the template bone lengths
        # Each bone keeps its filtered direction and gets its template length -> R2 (main Option 1).
        fitted = fit_bone_lengths(filtered, self.template_lengths, hand)

        # R3: personalised lengths + joint-angle limits
        # The same fitting with personal lengths -> R3.
        improved = fit_bone_lengths(filtered, self._lengths_r3(st, filtered), hand)
        # Joint-angle limits switched on?
        if cfg.angle_limits:
            # Correct impossible finger bends.
            improved = apply_angle_limits(improved, hand)

        # Pack all four stages into one result.
        return HandResult(hand, score, lm, zw, raw, filtered, fitted, improved)
