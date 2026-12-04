"""Legacy joint trajectory payloads and C2 interpolation, in radian SI units."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


def validate_samples(data, frequency):
    if isinstance(frequency, bool) or not isinstance(frequency, (int, np.integer)) or frequency <= 0:
        raise ValueError("trajectory frequency must be a positive integer in Hz")
    samples = np.array(data, dtype=np.float64, copy=True)
    if samples.ndim != 2 or samples.shape[1] != 18 or len(samples) < 2:
        raise ValueError("joint trajectory must contain N >= 2 rows of q[6], qdot[6], qddot[6]")
    if not np.isfinite(samples).all():
        raise ValueError("trajectory must contain finite values")
    return samples, int(frequency)


def read_binary(path):
    payload = Path(path).read_bytes()
    if len(payload) < 20:
        raise ValueError("trajectory is missing its five uint32 header fields")
    kind, frequency, groups, axes, count = np.frombuffer(payload[:20], dtype='<u4').tolist()
    if kind != 1 or groups != 3 or axes != 6:
        raise ValueError("only joint trajectories (type=1, groups=3, axes=6) are supported")
    if len(payload) != 20 + count * 18 * 8:
        raise ValueError("trajectory header count does not match its float64 payload")
    return validate_samples(np.frombuffer(payload[20:], dtype='<f8').reshape(count, 18), frequency)


def write_binary(path, data, frequency):
    samples, frequency = validate_samples(data, frequency)
    header = np.asarray([1, frequency, 3, 6, len(samples)], dtype='<u4')
    Path(path).write_bytes(header.tobytes() + samples.astype('<f8').tobytes(order='C'))


@dataclass
class SampledJointPath:
    samples: np.ndarray
    frequency: int
    start_time: float
    xyz: np.ndarray
    rotation: np.ndarray
    cartesian: bool = False
    settled: int = 0

    def __post_init__(self):
        self.samples, self.frequency = validate_samples(self.samples, self.frequency)
        self.knots = self.samples[:, :6]
        self.duration = (len(self.samples) - 1) / self.frequency

    def sample(self, elapsed):
        """Quintic Hermite interpolation: preserve q, qdot and qddot at samples.

        No time scaling or waypoint stop/start is introduced. After the last
        sample this demo engine holds the last position, so endpoint derivatives
        are required to be zero by Engine.move_samples.
        """
        if elapsed >= self.duration:
            return self.knots[-1].copy(), np.zeros(6), np.zeros(6)
        x = max(0., elapsed) * self.frequency
        index = min(int(x), len(self.samples) - 2)
        u = x - index
        h = 1.0 / self.frequency
        q0, v0, a0 = np.split(self.samples[index], 3)
        q1, v1, a1 = np.split(self.samples[index + 1], 3)
        delta = q1 - q0
        c0, c1, c2 = q0, h*v0, .5*h*h*a0
        c3 = 10*delta - h*(6*v0 + 4*v1) - h*h*(1.5*a0 - .5*a1)
        c4 = -15*delta + h*(8*v0 + 7*v1) + h*h*(1.5*a0 - a1)
        c5 = 6*delta - 3*h*(v0 + v1) - .5*h*h*(a0 - a1)
        q = c0 + u*(c1 + u*(c2 + u*(c3 + u*(c4 + u*c5))))
        v = (c1 + u*(2*c2 + u*(3*c3 + u*(4*c4 + u*5*c5)))) / h
        a = (2*c2 + u*(6*c3 + u*(12*c4 + u*20*c5))) / (h*h)
        return q, v, a

    def reference(self, elapsed):
        q, v, _ = self.sample(elapsed)
        return q, v
