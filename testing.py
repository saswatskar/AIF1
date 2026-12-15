"""
Top-down F1 car simulator (pygame).

Controls:  UP = throttle   DOWN = brake   LEFT/RIGHT = steer   R = reset   ESC = quit

Physics (all SI units, world frame is x right / y up, heading counter-clockwise):
  * dynamic single-track ("bicycle") model: states are vx, vy (body frame) and yaw rate
  * Pacejka-style saturating tyre curve with a friction circle (braking/accelerating
    uses up grip that cornering needs -> trail-braking and power oversteer emerge)
  * power-limited engine, traction-limited launch, brake bias
  * aero drag and downforce (grip grows with speed^2)
  * longitudinal weight transfer
  * kinematic model blended in below ~7 m/s so low speed is numerically stable
"""
import math
from collections import deque
from dataclasses import dataclass

import pygame

G = 9.81
RHO = 1.225


# ----------------------------------------------------------------------------
# Car physics
# ----------------------------------------------------------------------------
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


# ----------------------------------------------------------------------------
# Controllers: anything callable as controller(car, dt) -> (throttle, brake, steer)
#   throttle, brake in [0, 1]; steer in [-1, 1] (+1 = full left)
# ----------------------------------------------------------------------------
def approach(value, target, max_delta):
    if value < target:
        return min(value + max_delta, target)
    return max(value - max_delta, target)


class KeyboardController:
    def __init__(self):
        self.throttle = self.brake = self.steer = 0.0

    def __call__(self, car, dt):
        keys = pygame.key.get_pressed()

        # pedals: ramp up, release a bit faster
        self.throttle = approach(self.throttle, 1.0 if keys[pygame.K_UP] else 0.0,
                                 (2.5 if keys[pygame.K_UP] else 6.0) * dt)
        self.brake = approach(self.brake, 1.0 if keys[pygame.K_DOWN] else 0.0,
                              (6.0 if keys[pygame.K_DOWN] else 10.0) * dt)

        # steering: slower hands at speed, fast return to centre
        target = float(keys[pygame.K_LEFT]) - float(keys[pygame.K_RIGHT])
        steering_in = target != 0 and (self.steer * target >= 0)
        rate = 3.0 if steering_in else 5.0
        rate /= 1.0 + car.speed / 40.0
        self.steer = approach(self.steer, target, rate * dt)
        return self.throttle, self.brake, self.steer


# ----------------------------------------------------------------------------
# Rendering
# ----------------------------------------------------------------------------
class View:
    def __init__(self, screen):
        self.screen = screen
        self.w, self.h = screen.get_size()
        self.cx = self.cy = 0.0
        self.scale = 14.0   # pixels per metre

    def update(self, car, dt):
        self.cx, self.cy = car.x, car.y
        target = max(4.0, 14.0 - 0.11 * car.speed)       # zoom out with speed
        self.scale += (target - self.scale) * min(1.0, 3.0 * dt)

    def to_screen(self, wx, wy):
        return (self.w / 2 + (wx - self.cx) * self.scale,
                self.h / 2 - (wy - self.cy) * self.scale)


def draw_grid(view):
    step = 20
    half_w = view.w / 2 / view.scale
    half_h = view.h / 2 / view.scale
    x = math.floor((view.cx - half_w) / step) * step
    while x < view.cx + half_w + step:
        sx, _ = view.to_screen(x, 0)
        col = (70, 70, 80) if x % 100 == 0 else (40, 40, 46)
        pygame.draw.line(view.screen, col, (sx, 0), (sx, view.h))
        x += step
    y = math.floor((view.cy - half_h) / step) * step
    while y < view.cy + half_h + step:
        _, sy = view.to_screen(0, y)
        col = (70, 70, 80) if y % 100 == 0 else (40, 40, 46)
        pygame.draw.line(view.screen, col, (0, sy), (view.w, sy))
        y += step


def draw_car(view, car):
    def poly(points, colour, wheel_angle=0.0, centre=(0.0, 0.0)):
        pts = []
        ca, sa = math.cos(wheel_angle), math.sin(wheel_angle)
        for lx, ly in points:
            rx, ry = lx * ca - ly * sa + centre[0], lx * sa + ly * ca + centre[1]
            pts.append(view.to_screen(*car.world_point(rx, ry)))
        pygame.draw.polygon(view.screen, colour, pts)

    p = car.p
    wheel = [(-0.33, -0.17), (0.33, -0.17), (0.33, 0.17), (-0.33, 0.17)]
    for ly in (-0.80, 0.80):
        poly(wheel, (20, 20, 20), car.delta, (p.a, ly))      # front wheels steer
        poly(wheel, (20, 20, 20), 0.0, (-p.b, ly * 0.97))
    poly([(-2.2, -0.35), (1.0, -0.45), (3.0, -0.12), (3.0, 0.12), (1.0, 0.45), (-2.2, 0.35)],
         (200, 30, 30))
    poly([(2.7, -1.0), (3.1, -1.0), (3.1, 1.0), (2.7, 1.0)], (230, 230, 230))      # front wing
    poly([(-2.6, -0.6), (-2.2, -0.6), (-2.2, 0.6), (-2.6, 0.6)], (230, 230, 230))  # rear wing
    cx, cy = view.to_screen(*car.world_point(0.3, 0.0))
    pygame.draw.circle(view.screen, (240, 200, 30), (cx, cy), max(2, int(0.25 * view.scale)))


def draw_bar(screen, x, y, w, h, frac, colour, centred=False):
    pygame.draw.rect(screen, (60, 60, 60), (x, y, w, h), 1)
    if centred:
        mid = x + w / 2
        pygame.draw.rect(screen, colour, (min(mid, mid + frac * w / 2), y + 1, abs(frac) * w / 2, h - 2))
    else:
        pygame.draw.rect(screen, colour, (x + 1, y + 1, frac * (w - 2), h - 2))


def draw_hud(screen, font, car, ctrl):
    lines = [
        f"{car.speed * 3.6:6.0f} km/h",
        f"lat  {car.ay / G:+5.2f} g",
        f"long {car.ax / G:+5.2f} g",
    ]
    for i, text in enumerate(lines):
        screen.blit(font.render(text, True, (230, 230, 230)), (20, 20 + 28 * i))
    base = screen.get_height() - 110
    screen.blit(font.render("THR", True, (150, 150, 150)), (20, base))
    draw_bar(screen, 80, base + 2, 200, 16, ctrl.throttle, (60, 200, 80))
    screen.blit(font.render("BRK", True, (150, 150, 150)), (20, base + 30))
    draw_bar(screen, 80, base + 32, 200, 16, ctrl.brake, (220, 60, 60))
    screen.blit(font.render("STR", True, (150, 150, 150)), (20, base + 60))
    draw_bar(screen, 80, base + 62, 200, 16, ctrl.steer, (80, 160, 240), centred=True)


# ----------------------------------------------------------------------------
def main():
    pygame.init()
    screen = pygame.display.set_mode((1280, 720))
    pygame.display.set_caption("F1 sim")
    clock = pygame.time.Clock()
    font = pygame.font.Font(None, 28)

    car = F1Car()
    controller = KeyboardController()
    view = View(screen)
    skids = deque(maxlen=1500)

    running = True
    while running:
        dt = min(clock.tick(60) / 1000.0, 1 / 30)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    car.reset()
                    skids.clear()

        throttle, brake, steer = controller(car, dt)
        car.step(throttle, brake, steer, dt)

        if car.speed > 8:
            if car.rear_usage > 0.95:
                skids.append(car.world_point(-car.p.b, -0.78))
                skids.append(car.world_point(-car.p.b, 0.78))
            if car.front_usage > 0.95:
                skids.append(car.world_point(car.p.a, -0.80))
                skids.append(car.world_point(car.p.a, 0.80))

        view.update(car, dt)
        screen.fill((25, 25, 30))
        draw_grid(view)
        for pt in skids:
            pygame.draw.circle(screen, (15, 15, 15), view.to_screen(*pt), 2)
        draw_car(view, car)
        draw_hud(screen, font, car, controller)
        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()