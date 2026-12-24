"""Step 2: temporal filters, vectorised over many scalar signals at once.

AdaptiveLowPass  - a simplified One-Euro style adaptive low-pass filter:
                   y_t = a x_t + (1 - a) y_{t-1},  a = clip(0.3 + 1.5 |x_t - x_{t-1}|, 0.1, 0.8)
ConstantVelocityKalman - per-scalar Kalman filter with state [position, velocity].
                   setting 1 (default): q_pos=0.1, q_vel=0.01, r=10, p0=1000
                   setting 2:           q_pos=0.01, q_vel=0.01, r=1, p0=1
                   (a 6-state 3D filter with a diagonal model equals three of these filters)
"""
# Lets type hints name a class before it is defined.
from __future__ import annotations

# numpy: maths on arrays.
import numpy as np


# Adaptive low-pass filter: smooths strongly when the hand is still, lightly when it moves fast.
class AdaptiveLowPass:
    # base 0.3 = normal weight of the new value; gain 1.5 = how fast that weight grows with motion; lo / hi = limits.
    def __init__(self, base: float = 0.3, gain: float = 1.5, lo: float = 0.1, hi: float = 0.8):
        # Store the four settings.
        self.base, self.gain, self.lo, self.hi = base, gain, lo, hi
        # Last raw input (to measure how fast the signal changes).
        self.prev_raw: np.ndarray | None = None
        # Last filtered output.
        self.prev_out: np.ndarray | None = None

    # Filter one frame. x holds all values at once (e.g. 63 = 21 joints x 3 coordinates).
    def __call__(self, x: np.ndarray) -> np.ndarray:
        # As floating-point numbers.
        x = np.asarray(x, dtype=np.float64)
        # First frame: nothing to smooth with.
        if self.prev_raw is None:
            # Remember it as both the previous input and the previous output.
            self.prev_raw, self.prev_out = x.copy(), x.copy()
            # Return it unchanged.
            return x.copy()
        # Weight a = 0.3 + 1.5 x (change since last frame), kept between 0.1 and 0.8. Fast motion -> a near 0.8 (follow quickly).
        a = np.clip(self.base + self.gain * np.abs(x - self.prev_raw), self.lo, self.hi)
        # Blend: a parts new value + (1 - a) parts previous output.
        y = a * x + (1.0 - a) * self.prev_out
        # Remember this frame for the next call.
        self.prev_raw, self.prev_out = x.copy(), y
        # Return the smoothed values.
        return y

    # Forget the history.
    def reset(self) -> None:
        # The next frame starts fresh.
        self.prev_raw = self.prev_out = None


# Kalman filter for every value: it tracks position AND velocity, so it can predict the next frame.
class ConstantVelocityKalman:
    """N independent 1D constant-velocity Kalman filters (state: position, velocity)."""

    # Setting 1 (main): r = 10, it trusts its own prediction more -> smoother.
    SETTING1 = dict(q_pos=0.1, q_vel=0.01, r=10.0, p0=1000.0)
    # Setting 2 (ablation): r = 1, it trusts the measurements more -> follows faster, smooths less.
    SETTING2 = dict(q_pos=0.01, q_vel=0.01, r=1.0, p0=1.0)

    # q_pos, q_vel = process noise (how much the motion may change); r = measurement noise; p0 = starting uncertainty.
    def __init__(self, q_pos: float = 0.1, q_vel: float = 0.01, r: float = 10.0, p0: float = 1000.0):
        # Q: process noise matrix (diagonal).
        self.Q = np.diag([q_pos, q_vel])
        # Measurement noise: how noisy the MediaPipe values are believed to be.
        self.r = float(r)
        # Starting uncertainty (large = 'we know nothing yet').
        self.p0 = float(p0)
        # State: [position, velocity] for every value.
        self.x: np.ndarray | None = None  # (N, 2)
        # Uncertainty of every state (one 2x2 covariance matrix per value).
        self.P: np.ndarray | None = None  # (N, 2, 2)

    # Has the filter seen its first frame?
    def initialised(self) -> bool:
        # Yes if the state exists.
        return self.x is not None

    # Start the filter from the first measurement.
    def init(self, z: np.ndarray) -> None:
        # Flatten into one long list of values.
        z = np.asarray(z, dtype=np.float64).ravel()
        # Position = first measurement, velocity = 0.
        self.x = np.stack([z, np.zeros_like(z)], axis=1)
        # The same large uncertainty p0 for every value.
        self.P = np.repeat((np.eye(2) * self.p0)[None], z.size, axis=0)

    # Predict step: guess the state dt seconds later.
    def predict(self, dt: float) -> np.ndarray:
        # Motion model: new position = position + velocity x dt; the velocity stays the same.
        F = np.array([[1.0, dt], [0.0, 1.0]])
        # Apply the motion model to every state.
        self.x = self.x @ F.T
        # Predicting makes us less sure: P = F P F^T + Q.
        self.P = F @ self.P @ F.T + self.Q
        # Return the predicted positions.
        return self.x[:, 0].copy()

    # Update step: correct the prediction with the new measurement.
    def update(self, z: np.ndarray) -> np.ndarray:
        # Flatten the measurement.
        z = np.asarray(z, dtype=np.float64).ravel()
        # Compare the measurement with the prediction.
        y = z - self.x[:, 0]                           # residual (H = [1, 0])
        S = self.P[:, 0, 0] + self.r                   # residual variance
        K = self.P[:, :, 0] / S[:, None]               # (N, 2) gain
        # Move the state towards the measurement by the Kalman gain (big gain = trust the measurement).
        self.x = self.x + K * y[:, None]
        # 2x2 identity matrix.
        I = np.eye(2)[None]
        # We only measure the position, not the velocity: H = [1, 0].
        H = np.array([1.0, 0.0])
        # Using a measurement makes us more sure: P = (I - K H) P.
        self.P = (I - K[:, :, None] * H[None, None, :]) @ self.P
        # Return the corrected (filtered) positions.
        return self.x[:, 0].copy()

    # One full frame: start if needed, then predict, then update.
    def step(self, z: np.ndarray, dt: float) -> np.ndarray:
        """Initialise on first call, then predict + update."""
        # Remember the input shape (e.g. 21 x 3) so the output has the same shape.
        shape = np.shape(z)
        # First frame?
        if self.x is None:
            # Start the filter from it.
            self.init(z)
        # Predict forward by dt seconds.
        self.predict(dt)
        # Correct with the measurement, and give the result the input's shape.
        return self.update(z).reshape(shape)

    # Forget the history.
    def reset(self) -> None:
        # The next frame starts fresh.
        self.x = self.P = None
