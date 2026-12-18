import math
import unittest

import numpy as np
import torch

from car import F1Car
from neural_net import F1Net
from track import LapTracker, Track

TRACK = Track.test_circuit()


def place(car, progress, offset=0.0):
    """Put the car at a lap fraction, `offset` metres left of the centreline."""
    a, b = TRACK.center_at(progress), TRACK.center_at(progress + 1e-4)
    h = math.atan2(*(b - a)[::-1])
    car.x = a[0] - offset * math.sin(h)
    car.y = a[1] + offset * math.cos(h)
    car.psi = h


def drive(tracker, car, start, end, offset=lambda i: 0.0):
    n = int(abs(end - start) * TRACK.length) + 2      # about 1 m per step
    for i, p in enumerate(np.linspace(start, end, n)):
        place(car, p, offset(i))
        tracker.update(car)
    return tracker.progress


def setup(progress):
    car = F1Car()
    place(car, progress)
    return car, LapTracker(TRACK, car)


class Progress(unittest.TestCase):
    def test_forward_over_line_and_laps(self):
        car, t = setup(0.0)
        self.assertAlmostEqual(drive(t, car, 0.0, 0.98), 0.98, 3)
        self.assertAlmostEqual(drive(t, car, 0.98, 1.02), 1.02, 3)
        self.assertEqual(t.laps_completed, 1)
        self.assertAlmostEqual(drive(t, car, 1.02, 2.02), 2.02, 3)
        self.assertEqual(t.laps_completed, 2)

    def test_backward_over_line(self):
        car, t = setup(0.02)
        self.assertAlmostEqual(drive(t, car, 0.02, -0.02), -0.02, 3)
        self.assertEqual(t.laps_completed, 0)
        self.assertAlmostEqual(drive(t, car, -0.02, 0.02), 0.02, 3)
        self.assertEqual(t.laps_completed, 0)

    def test_jitter_on_line(self):
        car, t = setup(0.0)
        for _ in range(100):
            drive(t, car, -0.001, 0.001)
            drive(t, car, 0.001, -0.001)
        self.assertLess(abs(t.progress), 0.002)
        self.assertEqual(t.laps_completed, 0)

    def test_weaving_has_no_jumps(self):
        car, t = setup(0.0)
        last = 0.0
        for i, p in enumerate(np.linspace(0, 1.05, 1500)):
            place(car, p, 6.0 * math.sin(i / 3))
            now = t.update(car)
            self.assertLess(abs(now - last) * TRACK.length, 8.0)
            last = now
        self.assertAlmostEqual(last, 1.05, 2)

    def test_teleport_does_not_add_progress(self):
        car, t = setup(0.1)
        place(car, 0.6)
        self.assertAlmostEqual(t.update(car), 0.1, 3)


class Observation(unittest.TestCase):
    def test_shape_and_finite(self):
        rng = np.random.default_rng(0)
        car = F1Car()
        for _ in range(200):
            car.reset(*rng.uniform(-400, 400, 2), rng.uniform(-10, 10))
            car.vx, car.vy, car.ax, car.ay = rng.uniform(-90, 90, 4)
            obs = TRACK.observation(car, rng.uniform(-3, 30))
            self.assertEqual(obs.shape, (48,))
            self.assertTrue(np.isfinite(obs).all())

    def test_local_frame(self):
        car = F1Car()
        car.reset(*TRACK.start_pose())
        obs = TRACK.observation(car, 0.0)
        np.testing.assert_allclose(obs[0:2], [0, 0.07], atol=1e-3)    # inner: 7 m left
        np.testing.assert_allclose(obs[22:24], [0, -0.07], atol=1e-3)  # outer: 7 m right


class Network(unittest.TestCase):
    def test_shapes_and_ranges(self):
        net = F1Net()
        self.assertEqual(net(np.zeros(48, np.float32)).shape, (3,))
        out = net(torch.randn(256, 48) * 100)
        self.assertEqual(out.shape, (256, 3))
        self.assertTrue(((out[:, :2] >= 0) & (out[:, :2] <= 1)).all())
        self.assertTrue((out[:, 2].abs() <= 1).all())


if __name__ == "__main__":
    unittest.main()
