import math
import os
import unittest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")   # headless pygame for the render test
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np
from gymnasium.utils.env_checker import check_env

from f1_env import MAX_SPEED, W_INSIDE, W_OFF, F1Env, TrackBoundary
from track import Track

ZERO = np.zeros(3, np.float32)


def teleport(env, progress, offset=0.0):
    """Put the car on the track at a lap fraction, `offset` metres left of the centreline."""
    t, car = env.track, env.car
    c = t.center_at(progress)
    d = t.center_at(progress + 1e-4) - c
    h = math.atan2(d[1], d[0])
    car.x, car.y, car.psi = c[0] - offset * math.sin(h), c[1] + offset * math.cos(h), h


class Boundary(unittest.TestCase):
    def test_inside_outside(self):
        t = Track.test_circuit()
        b = TrackBoundary(t)
        c = t.center_at(0.3)
        left = (t.inner_at(0.3) - c) / 7.0                       # unit vector, centreline -> inner
        pts = [c, c + left * 6.9, c - left * 6.9, c + left * 7.1, c - left * 7.1,
               [0.0, 0.0],                                        # infield
               [1000.0, 1000.0]]                                  # far away
        np.testing.assert_array_equal(b.contains(pts), [1, 1, 1, 0, 0, 0, 0])


class Env(unittest.TestCase):
    def setUp(self):
        self.env = F1Env(max_steps=200)

    def tearDown(self):
        self.env.close()

    def test_gymnasium_checker(self):
        check_env(F1Env(), skip_render_check=True)

    def test_spaces_and_reset(self):
        obs, info = self.env.reset(seed=0)
        self.assertEqual(obs.shape, (48,))
        self.assertEqual(obs.dtype, np.float32)
        self.assertTrue(self.env.observation_space.contains(obs))
        self.assertEqual(self.env.action_space.shape, (3,))
        self.assertEqual(info["laps_completed"], 0)
        self.assertAlmostEqual(info["progress"], 0.0, 5)

    def test_random_steps_and_reward_formula(self):
        self.env.reset(seed=1)
        length = self.env.track.length
        for _ in range(100):
            before = self.env.tracker.progress
            obs, r, term, trunc, info = self.env.step(self.env.action_space.sample())
            self.assertEqual(obs.shape, (48,))
            self.assertTrue(np.isfinite(obs).all())
            self.assertTrue(self.env.observation_space.contains(obs))
            expected_ds = (self.env.tracker.progress - before) * length
            expected = 1.0 * expected_ds + W_INSIDE * info["inside"] - W_OFF * (not info["inside"])
            self.assertAlmostEqual(info["delta_s"], expected_ds, 9)
            self.assertAlmostEqual(r, expected, 6)
            if term or trunc:
                self.env.reset()

    def test_forward_positive_backward_negative(self):
        self.env.reset(seed=0)
        teleport(self.env, 0.0005)                                # ~0.7 m ahead of the start
        _, r, term, _, info = self.env.step(ZERO)
        self.assertGreater(info["delta_s"], 0.5)
        self.assertAlmostEqual(r, info["delta_s"] + W_INSIDE, 6)
        self.env.reset(seed=0)
        teleport(self.env, -0.0005)                               # ~0.7 m behind, across the line
        _, r, term, _, info = self.env.step(ZERO)
        self.assertLess(info["delta_s"], -0.5)
        self.assertLess(r, 0.0)
        self.assertFalse(term)

    def test_leaving_track_terminates(self):
        self.env.reset(seed=0)
        teleport(self.env, 0.3, offset=9.0)                       # 2 m beyond the boundary
        _, r, term, trunc, info = self.env.step(ZERO)
        self.assertTrue(term and not trunc)
        self.assertEqual(info["termination_reason"], "off_track")
        self.assertAlmostEqual(r, -W_OFF, delta=1.0)

    def test_driving_straight_eventually_leaves(self):
        env = F1Env(max_steps=3000)
        env.reset(seed=0)
        for i in range(3000):
            _, _, term, trunc, info = env.step(np.array([1, 0, 0], np.float32))
            if term or trunc:
                break
        self.assertTrue(term)
        self.assertEqual(info["termination_reason"], "off_track")

    def test_off_track_rules(self):
        # 6.5 m left of the centreline: the left wheels (+0.8 m) cross the 7 m boundary,
        # the car's reference point does not.
        for rule, expect_term in (("any_wheel", True), ("all_wheels", False), ("centre", False)):
            env = F1Env(off_track_rule=rule)
            env.reset(seed=0)
            teleport(env, 0.3, offset=6.5)
            self.assertEqual(env.step(ZERO)[2], expect_term, rule)

    def test_truncation(self):
        env = F1Env(max_steps=5)
        env.reset(seed=0)
        for i in range(5):
            _, _, term, trunc, _ = env.step(ZERO)
            self.assertFalse(term)
            self.assertEqual(trunc, i == 4)

    def test_invalid_physics(self):
        self.env.reset(seed=0)
        self.env.car.x = float("nan")
        obs, r, term, trunc, info = self.env.step(ZERO)
        self.assertTrue(term)
        self.assertEqual(info["termination_reason"], "invalid_physics")
        self.assertTrue(np.isfinite(obs).all())
        self.env.reset(seed=0)
        self.env.car.vx = MAX_SPEED * 2
        self.assertEqual(self.env.step(ZERO)[4]["termination_reason"], "invalid_physics")

    def test_bad_action_rejected(self):
        self.env.reset(seed=0)
        with self.assertRaises(ValueError):
            self.env.step([np.nan, 0, 0])
        with self.assertRaises(ValueError):
            self.env.step([0, 0])

    def test_reset_resets_state_and_seed(self):
        env = F1Env(random_start=True)
        a, _ = env.reset(seed=5)
        for _ in range(30):
            env.step(np.array([1, 0, 0.2], np.float32))
        b, _ = env.reset(seed=5)
        np.testing.assert_array_equal(a, b)                       # same seed, same start
        self.assertEqual(env.car.speed, 0.0)
        c, _ = env.reset(seed=6)
        self.assertFalse(np.array_equal(a, c))                    # different seed, different start
        for seed in range(50):                                    # random starts are always valid
            env.reset(seed=seed)
            self.assertTrue(env._is_inside())

    def test_render_rgb_array(self):
        env = F1Env(render_mode="rgb_array")
        env.reset(seed=0)
        env.step(ZERO)
        frame = env.render()
        self.assertEqual(frame.shape, (720, 1280, 3))
        self.assertEqual(frame.dtype, np.uint8)
        env.close()


class StableBaselines(unittest.TestCase):
    def test_sb3_env_checker(self):
        try:
            from stable_baselines3.common.env_checker import check_env as sb3_check
        except ImportError:
            self.skipTest("stable-baselines3 not installed")
        sb3_check(F1Env(), warn=True, skip_render_check=True)


if __name__ == "__main__":
    unittest.main()
