"""Gymnasium environment around the existing F1 simulator (car.py + track.py).

Per step:  action -> car.step(throttle, brake, steer, dt) -> LapTracker.update(car)
           -> Track.observation(car, tracker.progress) -> reward / termination.

Action (float32, shape (3,)):  [throttle 0..1, brake 0..1, steer -1..1]  (+1 = left)
Observation (float32, shape (48,)):  exactly Track.observation(); see track.py for the
    layout and the normalisation scales.
Reward:  r = W_PROGRESS * delta_s  +  W_INSIDE * inside  -  W_OFF * outside
    delta_s = change in continuous lap progress * track.length (metres, negative when
    going backwards).
"""
import math
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from car import F1Car
from track import OBS_SIZE, LapTracker, Track

# Reward weights (r = 1.0*delta_s + 0.1*inside - 100*outside)
W_PROGRESS = 1.0
W_INSIDE = 0.1
W_OFF = 100.0

MAX_SPEED = 150.0   # m/s (540 km/h). Anything faster means the physics has blown up.

# Observation bounds. The 48 values are already normalised by track.py (geometry /100 m,
# speed /100 m/s, accelerations /50 m/s^2). The bounds are loose; they exist so values
# stay in a sane range, not to rescale. Progress is unbounded (it grows with every lap).
_GEOMETRY_LIMIT = 5.0   # +-500 m
_OBS_LOW = np.array([-_GEOMETRY_LIMIT] * 44 + [-np.inf, 0.0, -5.0, -5.0], dtype=np.float32)
_OBS_HIGH = np.array([_GEOMETRY_LIMIT] * 44 + [np.inf, 3.0, 5.0, 5.0], dtype=np.float32)


class TrackBoundary:
    """Inside-the-track test built from the boundary polylines only.

    The track is the ring between the two closed boundary loops, so a point is on the
    track when it is inside exactly one of them (XOR). That also rejects the infield
    and the outside, and does not assume constant width or which loop is called "inner".
    """

    def __init__(self, track):
        self._edges = [(np.asarray(p, float), np.roll(np.asarray(p, float), -1, axis=0))
                       for p in (track.inner, track.outer)]

    @staticmethod
    def _in_polygon(points, a, b):
        # Ray casting: count polygon edges crossed by a ray going towards +x from each point.
        x, y = points[:, 0:1], points[:, 1:2]                    # (K, 1)
        straddles = (a[:, 1] > y) != (b[:, 1] > y)               # (K, N) edge spans the ray's y
        dy = np.where(b[:, 1] == a[:, 1], 1.0, b[:, 1] - a[:, 1])  # horizontal edges never straddle
        x_cross = a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0]) / dy
        return ((straddles & (x < x_cross)).sum(axis=1) % 2) == 1

    def contains(self, points):
        """points: (K, 2) world coordinates -> bool array (K,), True where on the track."""
        pts = np.atleast_2d(np.asarray(points, float))
        in_a = self._in_polygon(pts, *self._edges[0])
        in_b = self._in_polygon(pts, *self._edges[1])
        return in_a ^ in_b


class F1Env(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    OFF_TRACK_RULES = ("any_wheel", "all_wheels", "centre")

    def __init__(self, track=None, params=None, dt=1 / 60, max_steps=3000,
                 off_track_rule="any_wheel", random_start=False,
                 render_mode=None, window_size=(1280, 720)):
        """
        dt              seconds of simulated time per env step (car.step handles substeps).
        max_steps       episode is truncated after this many steps.
        off_track_rule  'any_wheel': off track once any wheel is outside the boundaries (strict);
                        'all_wheels': only when all four wheels are outside (F1 rule);
                        'centre': when the car's reference point (x, y) is outside.
        random_start    False: always start on the line, at rest. True: random lap position,
                        small lateral offset and heading error, drawn from the env's seeded RNG.
        """
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"render_mode must be None or one of {self.metadata['render_modes']}")
        if off_track_rule not in self.OFF_TRACK_RULES:
            raise ValueError(f"off_track_rule must be one of {self.OFF_TRACK_RULES}")
        self.track = track or Track.test_circuit()
        self.boundary = TrackBoundary(self.track)
        self.car = F1Car(params)
        self.tracker = LapTracker(self.track, self.car)
        self.dt, self.max_steps = dt, max_steps
        self.off_track_rule, self.random_start = off_track_rule, random_start
        self.render_mode, self.window_size = render_mode, window_size

        self.action_space = spaces.Box(low=np.array([0.0, 0.0, -1.0], dtype=np.float32),
                                       high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
                                       dtype=np.float32)
        self.observation_space = spaces.Box(_OBS_LOW, _OBS_HIGH, dtype=np.float32)
        assert self.observation_space.shape == (OBS_SIZE,)

        self._steps = 0
        self._last_action = SimpleNamespace(throttle=0.0, brake=0.0, steer=0.0)   # for the HUD
        self._ui = None   # pygame objects, created lazily by render()

    # ------------------------------------------------------------------ helpers
    def _wheel_points(self):
        c, p = self.car, self.car.p
        # same wheel positions that car.py / main.py use for drawing and skid marks
        return np.array([c.world_point(p.a, 0.80), c.world_point(p.a, -0.80),
                         c.world_point(-p.b, 0.78), c.world_point(-p.b, -0.78)])

    def _is_inside(self):
        if self.off_track_rule == "centre":
            return bool(self.boundary.contains([[self.car.x, self.car.y]])[0])
        wheels = self.boundary.contains(self._wheel_points())
        return bool(wheels.all() if self.off_track_rule == "any_wheel" else wheels.any())

    def _physics_valid(self):
        c = self.car
        values = (c.x, c.y, c.psi, c.vx, c.vy, c.r, c.ax, c.ay)
        return all(math.isfinite(v) for v in values) and c.speed <= MAX_SPEED

    def _get_obs(self):
        obs = self.track.observation(self.car, self.tracker.progress)
        obs = np.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)   # only matters after a blow-up
        return np.clip(obs, _OBS_LOW, _OBS_HIGH).astype(np.float32)

    def _info(self, delta_s=0.0, inside=True, reason=None):
        return {"progress": float(self.tracker.progress),             # continuous, in laps
                "lap_fraction": float(self.tracker.progress % 1.0),
                "laps_completed": int(self.tracker.laps_completed),
                "delta_s": float(delta_s),                            # metres this step
                "inside": bool(inside),
                "speed": float(self.car.speed) if math.isfinite(self.car.speed) else float("nan"),
                "termination_reason": reason}

    def _start_pose(self):
        if not self.random_start:
            return self.track.start_pose()
        t, rng = self.track, self.np_random
        p = rng.uniform(0.0, 1.0)
        eps = 1.0 / t.length                                   # 1 m either side for the tangent
        centre = t.center_at(p)
        tangent = t.center_at(p + eps) - t.center_at(p - eps)
        heading = math.atan2(tangent[1], tangent[0])
        half_width = 0.5 * np.linalg.norm(t.inner_at(p) - t.outer_at(p))
        offset = rng.uniform(-1, 1) * min(2.0, 0.3 * half_width)
        x = centre[0] - offset * math.sin(heading)             # +offset = left of the centreline
        y = centre[1] + offset * math.cos(heading)
        return float(x), float(y), heading + rng.uniform(-0.1, 0.1)

    # ------------------------------------------------------------------ Gymnasium API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)                               # seeds self.np_random
        self.car.reset(*self._start_pose())
        self.tracker.reset(self.car)
        self._steps = 0
        self._last_action = SimpleNamespace(throttle=0.0, brake=0.0, steer=0.0)
        if self.render_mode == "human":
            self.render()
        return self._get_obs(), self._info()

    def step(self, action):
        action = np.asarray(action, dtype=np.float64).reshape(-1)
        if action.shape != (3,) or not np.isfinite(action).all():
            raise ValueError(f"action must be 3 finite values [throttle, brake, steer], got {action}")
        throttle, brake, steer = np.clip(action, self.action_space.low, self.action_space.high)
        self._last_action = SimpleNamespace(throttle=float(throttle), brake=float(brake),
                                            steer=float(steer))

        progress_old = self.tracker.progress
        try:
            self.car.step(float(throttle), float(brake), float(steer), self.dt)
            valid = self._physics_valid()
        except (ValueError, OverflowError, ZeroDivisionError):   # math domain/overflow errors
            valid = False

        if valid:
            self.tracker.update(self.car)
            delta_s = (self.tracker.progress - progress_old) * self.track.length
            inside = self._is_inside()
            reason = None if inside else "off_track"
        else:
            delta_s, inside, reason = 0.0, False, "invalid_physics"

        reward = W_PROGRESS * delta_s + W_INSIDE * float(inside) - W_OFF * float(not inside)
        terminated = not inside
        self._steps += 1
        truncated = (not terminated) and self._steps >= self.max_steps

        if self.render_mode == "human":
            self.render()
        return (self._get_obs(), float(reward), terminated, truncated,
                self._info(delta_s, inside, reason))

    # ------------------------------------------------------------------ rendering
    def _init_ui(self):
        import pygame
        import main as ui   # reuse View / draw_* from the existing simulator (imported lazily)
        pygame.init()
        if self.render_mode == "human":
            screen = pygame.display.set_mode(self.window_size)
            pygame.display.set_caption("F1 sim (Gym env)")
        else:
            screen = pygame.Surface(self.window_size)
        self._ui = SimpleNamespace(pygame=pygame, ui=ui, screen=screen,
                                   view=ui.View(screen), font=pygame.font.Font(None, 28),
                                   clock=pygame.time.Clock())

    def render(self):
        if self.render_mode is None:
            return None
        if self._ui is None:
            self._init_ui()
        u, car = self._ui, self.car
        u.view.update(car, self.dt)
        u.screen.fill((25, 25, 30))
        u.ui.draw_grid(u.view)
        u.ui.draw_track(u.view, self.track, True)
        u.ui.draw_car(u.view, car)
        u.ui.draw_hud(u.screen, u.font, car, self._last_action, self.tracker, "gym agent")
        if self.render_mode == "human":
            u.pygame.event.pump()
            u.pygame.display.flip()
            u.clock.tick(self.metadata["render_fps"])
            return None
        return np.transpose(u.pygame.surfarray.array3d(u.screen), (1, 0, 2))   # (H, W, 3) uint8

    def close(self):
        if self._ui is not None:
            self._ui.pygame.quit()
            self._ui = None
