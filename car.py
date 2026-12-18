"""
F1 car physics (all SI units, world frame is x right / y up, heading counter-clockwise).

  * dynamic single-track ("bicycle") model: states are vx, vy (body frame) and yaw rate
  * Pacejka-style saturating tyre curve with a friction circle (braking/accelerating
    uses up grip that cornering needs -> trail-braking and power oversteer emerge)
  * power-limited engine, traction-limited launch, brake bias
  * aero drag and downforce (grip grows with speed^2)
  * longitudinal weight transfer
  * kinematic model blended in below ~7 m/s so low speed is numerically stable
"""
import math
from dataclasses import dataclass

G = 9.81
RHO = 1.225


@dataclass
class F1Params:
    mass: float = 800.0            # kg, with driver
    iz: float = 1100.0             # kg m^2, yaw inertia
    wheelbase: float = 3.6         # m
    front_weight: float = 0.45     # static weight fraction on the front axle
    cg_height: float = 0.30        # m
    power: float = 750e3           # W
    max_drive_force: float = 40e3  # N (gearing limit at very low speed)
    engine_brake: float = 1500.0   # N, when off throttle
    max_brake_force: float = 55e3  # N requested at 100% pedal (tyres clamp it)
    brake_bias: float = 0.62       # front share; > ideal so the front locks first (stable)
    traction_control: bool = True  # keeps drive force inside the rear friction circle
    abs_assist: bool = True        # keeps brake force inside the friction circle (no lock-up)
    cda: float = 1.3               # drag area, m^2
    cla: float = 3.5               # downforce area, m^2
    aero_front: float = 0.42       # < front_weight => mild understeer at speed
    crr: float = 0.015             # rolling resistance
    mu: float = 1.8                # tyre grip coefficient
    tyre_B: float = 16.0           # tyre stiffness factor
    tyre_C: float = 1.4            # tyre shape factor

    @property
    def a(self):   # CG -> front axle
        return self.wheelbase * (1 - self.front_weight)

    @property
    def b(self):   # CG -> rear axle
        return self.wheelbase * self.front_weight


def smoothstep(x):
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


class F1Car:
    SUBSTEPS = 4   # physics runs at 4x the frame rate for stability

    def __init__(self, params=None, x=0.0, y=0.0, heading=0.0):
        self.p = params or F1Params()
        self.reset(x, y, heading)

    def reset(self, x=0.0, y=0.0, heading=0.0):
        self.x, self.y, self.psi = x, y, heading
        self.vx = self.vy = self.r = 0.0       # body-frame velocity, yaw rate
        self.ax = self.ay = 0.0                # body-frame accelerations (m/s^2)
        self.delta = 0.0                       # front wheel angle (rad)
        self.front_usage = self.rear_usage = 0.0   # 0..1 of available grip used
        self.fyf = self.fyr = 0.0              # last lateral forces (for the driver aids)

    @property
    def speed(self):
        return math.hypot(self.vx, self.vy)

    @staticmethod
    def steer_lock(v):
        """Max front wheel angle (rad): large when slow, small at speed."""
        return 0.05 + 0.32 / (1 + (v / 30.0) ** 2)

    def world_point(self, lx, ly):
        c, s = math.cos(self.psi), math.sin(self.psi)
        return self.x + lx * c - ly * s, self.y + lx * s + ly * c

    # -- one frame --------------------------------------------------------
    def step(self, throttle, brake, steer, dt):
        h = dt / self.SUBSTEPS
        for _ in range(self.SUBSTEPS):
            self._substep(throttle, brake, steer, h)

    def _tyre_fy(self, alpha, fz, fx):
        p = self.p
        grip = p.mu * fz
        dy = math.sqrt(max(grip * grip - fx * fx, 0.0))      # friction circle
        return dy * math.sin(p.tyre_C * math.atan(p.tyre_B * alpha))

    def _substep(self, throttle, brake, steer, dt):
        p = self.p
        vx, vy, r = self.vx, self.vy, self.r
        v = math.hypot(vx, vy)
        a, b, L = p.a, p.b, p.wheelbase
        delta = steer * self.steer_lock(v)
        self.delta = delta

        # --- vertical loads: static + aero + longitudinal weight transfer
        down = 0.5 * RHO * p.cla * v * v
        transfer = p.mass * self.ax * p.cg_height / L
        fzf = max(p.mass * G * b / L + p.aero_front * down - transfer, 300.0)
        fzr = max(p.mass * G * a / L + (1 - p.aero_front) * down + transfer, 300.0)

        # --- longitudinal forces (rear-wheel drive, brakes on both axles)
        fwd = math.tanh(vx)                       # smooth sign, 0 at standstill
        f_eng = min(p.max_drive_force, p.power / max(vx, 1.0))
        f_drive = throttle * f_eng - (1 - throttle) * p.engine_brake * fwd
        req = brake * p.max_brake_force
        if p.traction_control and f_drive > 0:
            # leave grip for cornering: drive force may only use what lateral force doesn't
            left = math.sqrt(max((p.mu * fzr) ** 2 - self.fyr ** 2, 0.0))
            f_drive = min(f_drive, 0.9 * left)
        fxr = f_drive - req * (1 - p.brake_bias) * fwd
        fxf = -req * p.brake_bias * fwd
        if p.abs_assist:
            # a locked wheel has no sideways grip: cap braking to leave some for steering
            lim_f = 0.92 * math.sqrt(max((p.mu * fzf) ** 2 - self.fyf ** 2, 0.0))
            lim_r = 0.92 * math.sqrt(max((p.mu * fzr) ** 2 - self.fyr ** 2, 0.0))
            fxf = max(-lim_f, fxf)
            fxr = max(-lim_r, fxr) if fxr < 0 else fxr
        fxr = max(-p.mu * fzr, min(p.mu * fzr, fxr))
        fxf = max(-p.mu * fzf, min(p.mu * fzf, fxf))

        # --- lateral tyre forces from slip angles
        vxs = max(abs(vx), 3.0)
        alpha_f = delta - math.atan2(vy + a * r, vxs)
        alpha_r = -math.atan2(vy - b * r, vxs)
        # lateral tyre forces fade out at low speed (the kinematic model takes over)
        w = smoothstep((vx - 3.0) / 4.0)
        fyf = w * self._tyre_fy(alpha_f, fzf, fxf)
        fyr = w * self._tyre_fy(alpha_r, fzr, fxr)
        self.fyf, self.fyr = fyf, fyr

        self.front_usage = math.hypot(fxf, fyf) / (p.mu * fzf)
        self.rear_usage = math.hypot(fxr, fyr) / (p.mu * fzr)

        # --- resistance
        k_drag = 0.5 * RHO * p.cda
        roll = p.crr * (p.mass * G + down) * fwd
        cd, sd = math.cos(delta), math.sin(delta)
        fx = fxf * cd - fyf * sd + fxr - k_drag * v * vx - roll
        fy = fyf * cd + fxf * sd + fyr - k_drag * v * vy
        mz = a * (fyf * cd + fxf * sd) - b * fyr

        self.ax = fx / p.mass
        self.ay = fy / p.mass

        # --- integrate
        self.vx += (self.ax + vy * r) * dt
        self.vy += (self.ay - vx * r) * dt
        self.r += (mz / p.iz) * dt

        # --- low-speed: blend towards pure kinematic steering
        w = smoothstep((self.vx - 3.0) / 4.0)
        r_kin = self.vx * math.tan(delta) / L
        self.vy *= w
        self.r = w * self.r + (1 - w) * r_kin

        c, s = math.cos(self.psi), math.sin(self.psi)
        self.x += (self.vx * c - self.vy * s) * dt
        self.y += (self.vx * s + self.vy * c) * dt
        self.psi += self.r * dt
