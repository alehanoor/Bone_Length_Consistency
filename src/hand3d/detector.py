"""MediaPipe hand detector wrapper (legacy `solutions` API if present, else the Tasks API).

Returns, per detected hand: (label, score, landmarks) with landmarks a (21, 3)
array of MediaPipe's normalised coordinates (x, y in [0, 1], z relative to the wrist).

Handedness: MediaPipe assumes a mirrored (selfie) image. For a non-mirrored
image (a dataset, a RealSense stream) the label is swapped; pass
`mirrored_input=False` so this wrapper returns the true anatomical hand.
"""
# Lets type hints name a class before it is defined.
from __future__ import annotations

# os: file paths.
import os
# urllib: download the model file if it is missing.
import urllib.request

# numpy: arrays.
import numpy as np

# Download address of MediaPipe's hand model.
TASK_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                  "hand_landmarker/float16/latest/hand_landmarker.task")
# Where the model file is stored: models/hand_landmarker.task in the project.
DEFAULT_MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                  "models", "hand_landmarker.task")


# Swap left <-> right (any other label is kept).
def _swap(label: str) -> str:
    # Look the label up in a small dictionary.
    return {"left": "right", "right": "left"}.get(label, label)


# Wrapper around MediaPipe: image in, list of (hand, confidence, 21 landmarks) out.
class HandDetector:
    # max_hands: how many hands to find; mirrored_input: is the image a selfie (mirrored) view?
    def __init__(self, max_hands: int = 2, mirrored_input: bool = False, model_complexity: int = 0,
                 min_detection: float = 0.5, min_tracking: float = 0.5, video: bool = True,
                 model_path: str = DEFAULT_MODEL_PATH):
        # Import MediaPipe only when a detector is created.
        import mediapipe as mp
        # Keep the module.
        self.mp = mp
        # Remember whether the input is mirrored.
        self.mirrored_input = mirrored_input
        # Video mode (follows the hand between frames) or image mode.
        self.video = video
        # Last timestamp sent to MediaPipe (they must increase).
        self._ts = 0
        # Which MediaPipe interface is used.
        self.backend = None
        # Older MediaPipe versions have the 'solutions' interface:
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            # create the hand detector with these settings.
            self._hands = mp.solutions.hands.Hands(
                static_image_mode=not video, max_num_hands=max_hands, model_complexity=model_complexity,
                min_detection_confidence=min_detection, min_tracking_confidence=min_tracking)
            # Remember which interface.
            self.backend = "solutions"
        # Newer MediaPipe versions only have the 'tasks' interface:
        else:
            # Tasks interface.
            from mediapipe.tasks import python as mp_python
            # Its vision part.
            from mediapipe.tasks.python import vision
            # Model file missing?
            if not os.path.exists(model_path):
                # Create the models folder.
                os.makedirs(os.path.dirname(model_path), exist_ok=True)
                # Download the model.
                urllib.request.urlretrieve(TASK_MODEL_URL, model_path)
            # Settings of the hand landmarker.
            opts = vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=model_path),
                running_mode=vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE,
                num_hands=max_hands, min_hand_detection_confidence=min_detection,
                min_hand_presence_confidence=min_detection, min_tracking_confidence=min_tracking)
            # Create the detector.
            self._hands = vision.HandLandmarker.create_from_options(opts)
            # Remember which interface.
            self.backend = "tasks"

    # Detect hands in one RGB image.
    def __call__(self, rgb: np.ndarray, timestamp_ms: int | None = None) -> list[tuple[str, float, np.ndarray]]:
        """rgb: HxWx3 uint8 RGB image."""
        # Results list.
        out = []
        # Older interface:
        if self.backend == "solutions":
            # Run MediaPipe.
            res = self._hands.process(rgb)
            # No hand found?
            if not res.multi_hand_landmarks:
                # Return the empty list.
                return out
            # For every hand: its landmarks and its left / right label.
            for lms, hd in zip(res.multi_hand_landmarks, res.multi_handedness):
                # Best label for this hand.
                c = hd.classification[0]
                # The 21 landmarks as a (21, 3) array: x, y (fractions of the image), z (relative depth).
                lm = np.array([[p.x, p.y, p.z] for p in lms.landmark], dtype=np.float64)
                # Add (label, confidence, landmarks).
                out.append((c.label.lower(), float(c.score), lm))
        # Newer interface:
        else:
            # Wrap the image in MediaPipe's image type.
            img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            # Video mode?
            if self.video:
                # Timestamps must always increase (by at least 1 ms).
                self._ts = max(self._ts + 1, int(timestamp_ms) if timestamp_ms is not None else self._ts + 33)
                # Run MediaPipe in video mode.
                res = self._hands.detect_for_video(img, self._ts)
            # Image mode:
            else:
                # Run MediaPipe on the single image.
                res = self._hands.detect(img)
            # For every hand found:
            for lms, hd in zip(res.hand_landmarks, res.handedness):
                # Best label for this hand.
                c = hd[0]
                # The 21 landmarks as a (21, 3) array.
                lm = np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float64)
                # Add (label, confidence, landmarks).
                out.append((c.category_name.lower(), float(c.score), lm))
        # MediaPipe assumes a mirrored selfie image; for a normal image its left / right is swapped.
        if not self.mirrored_input:
            # Swap every label back to the true hand.
            out = [(_swap(l), s, lm) for l, s, lm in out]
        # keep the most confident detection per label
        # Best detection per label so far.
        best: dict[str, tuple[str, float, np.ndarray]] = {}
        # For every detection:
        for l, s, lm in out:
            # First one with this label, or more confident than the one kept?
            if l not in best or s > best[l][1]:
                # Keep it.
                best[l] = (l, s, lm)
        # Return at most one left and one right hand.
        return list(best.values())

    # Release MediaPipe's resources.
    def close(self) -> None:
        # Try to close it.
        try:
            # Close the detector.
            self._hands.close()
        # Ignore errors while closing.
        except Exception:
            pass
