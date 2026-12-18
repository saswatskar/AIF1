"""Track geometry, lap progress and observations. World units are metres.

Progress is measured in laps: 0.25 = quarter lap, 2.02 = 2% into the third lap.
"""
import math
import numpy as np

# Normalisation scales (input = raw value / scale). Adjust here.
POSITION_SCALE = 100.0   # m, boundary coordinates
PROGRESS_SCALE = 10.0    # laps
SPEED_SCALE = 100.0      # m/s (360 km/h)
ACCEL_SCALE = 50.0       # m/s^2 (~5 g)

LOOKAHEAD = np.arange(0.0, 101.0, 10.0)   # 0, 10, ..., 100 m
OBS_SIZE = 4 * len(LOOKAHEAD) + 4         # 48


class Track:
    def __init__(self, inner, outer):
        """inner/outer: (N, 2) points in driving order. Point i of each is the same
        lap fraction, point 0 is the start line, and the first point is not repeated."""
        inner, outer = np.asarray(inner, float), np.asarray(outer, float)
        if inner.shape != outer.shape or inner.ndim != 2 or inner.shape[1] != 2 or len(inner) < 3:
            raise ValueError("inner and outer must both have shape (N, 2), N >= 3")
        self.inner, self.outer = inner, outer
        self.center = (inner + outer) / 2
        closed = np.vstack([self.center, self.center[:1]])
        self._seg = np.diff(closed, axis=0)
        self._seg_len = np.hypot(*self._seg.T)
        if np.any(self._seg_len == 0):
            raise ValueError("duplicate consecutive points")
        cum = np.concatenate([[0.0], np.cumsum(self._seg_len)])
        self.length = cum[-1]
        self.s = cum / self.length            # progress of each point, 0.0 ... 1.0

    @classmethod
    def test_circuit(cls, n=600, width=14.0):
        """Rounded three-lobed loop, driven anticlockwise."""
        t = np.linspace(0, 2 * np.pi, n, endpoint=False)
        radius = 1 + 0.12 * np.cos(3 * t)
        c = np.column_stack([260 * radius * np.cos(t), 170 * radius * np.sin(t)])
        tan = np.roll(c, -1, axis=0) - np.roll(c, 1, axis=0)
        tan /= np.linalg.norm(tan, axis=1, keepdims=True)
        left = np.column_stack([-tan[:, 1], tan[:, 0]])     # points inwards when anticlockwise
        return cls(c + left * width / 2, c - left * width / 2)

    def _interp(self, points, progress):
        q = np.mod(progress, 1.0)
        closed = np.vstack([points, points[:1]])
        return np.stack([np.interp(q, self.s, closed[:, k]) for k in (0, 1)], axis=-1)

    def inner_at(self, progress):
        return self._interp(self.inner, progress)

    def outer_at(self, progress):
        return self._interp(self.outer, progress)

    def center_at(self, progress):
        return self._interp(self.center, progress)

    def start_pose(self):
        x, y = self.center[0]
        dx, dy = self.center[1] - self.center[-1]     # tangent at the line
        return float(x), float(y), math.atan2(dy, dx)

    def project(self, x, y, near=None, window=None):
        """Closest centreline point as (fraction in [0, 1), distance in m).
        With near/window, only points within +-window metres of progress `near` count."""
        rel = np.array([x, y]) - self.center
        t = np.clip((rel * self._seg).sum(1) / self._seg_len ** 2, 0.0, 1.0)
        start = self.s[:-1] * self.length
        along = start + t * self._seg_len
        if near is not None:
            # signed arc distance from `near` to each segment start, wrapped to half a lap
            offset = (start - near * self.length + self.length / 2) % self.length - self.length / 2
            # clamp the position on each segment to the window
            t_lo = np.clip((-window - offset) / self._seg_len, 0.0, 1.0)
            t_hi = np.clip((window - offset) / self._seg_len, 0.0, 1.0)
            valid = (offset + self._seg_len >= -window) & (offset <= window)
            t = np.clip(t, t_lo, t_hi)
            along = start + t * self._seg_len
        dist = np.linalg.norm(rel - t[:, None] * self._seg, axis=1)
        if near is not None:
            dist = np.where(valid, dist, np.inf)
        i = int(np.argmin(dist))
        return float(along[i] / self.length % 1.0), float(dist[i])

    def observation(self, car, progress):
        """float32 array of shape (48,):
          [0:22]  inner boundary, (forward, left) pairs at 0, 10, ..., 100 m ahead
          [22:44] outer boundary, same layout
          [44]    continuous progress (laps)
          [45]    speed
          [46]    longitudinal acceleration (+ forward)
          [47]    lateral acceleration (+ left)
        """
        p = progress + LOOKAHEAD / self.length       # distances are along the centreline
        c, s = math.cos(car.psi), math.sin(car.psi)
        to_local = np.array([[c, -s], [s, c]])       # row vector @ this = rotate by -psi
        pos = np.array([car.x, car.y])
        geometry = [((f(p) - pos) @ to_local).ravel() / POSITION_SCALE
                    for f in (self.inner_at, self.outer_at)]
        state = [progress / PROGRESS_SCALE, car.speed / SPEED_SCALE,
                 car.ax / ACCEL_SCALE, car.ay / ACCEL_SCALE]
        return np.concatenate(geometry + [state]).astype(np.float32)


class LapTracker:
    """Keeps continuous progress by adding up small signed steps along the centreline.

    Direction comes from how the car's position moves along the track, not from its
    heading, so sliding or driving backwards is counted correctly.
    """
    OFF_LIMIT = 25.0   # m from the centreline; beyond this progress is frozen

    MAX_STEP = 10.0    # m per update; more is a teleport (call reset instead)

    def __init__(self, track, car):
        self.track = track
        self.reset(car)

    def reset(self, car):
        frac, _ = self.track.project(car.x, car.y)
        # just behind the line counts as slightly negative, not as 99% of a lap
        self.progress = frac - 1.0 if frac > 0.5 else frac
        self.laps_completed = 0
        self._last = (car.x, car.y)

    def update(self, car):
        moved = math.hypot(car.x - self._last[0], car.y - self._last[1])
        self._last = (car.x, car.y)
        # a narrow search window stops jumps to another part of the circuit
        frac, dist = self.track.project(car.x, car.y, self.progress % 1.0, 2 * moved + 2.0)
        if moved <= self.MAX_STEP and dist <= self.OFF_LIMIT:
            self.progress += (frac - self.progress + 0.5) % 1.0 - 0.5
        # high-water mark: wobbling across the line cannot count a lap twice
        self.laps_completed = max(self.laps_completed, math.floor(self.progress))
        return self.progress
