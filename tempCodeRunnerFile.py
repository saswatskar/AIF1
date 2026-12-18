"""
Top-down F1 car simulator (pygame).

Controls:  UP = throttle   DOWN = brake   LEFT/RIGHT = steer
           N = keyboard / neural net   C = centreline   R = reset   ESC = quit
"""
import math
from collections import deque

import pygame
import torch

from car import F1Car, G
from neural_net import F1Net
from track import LapTracker, Track


# Controllers: controller(car, dt) -> (throttle, brake, steer)
#   throttle, brake in [0, 1]; steer in [-1, 1] (+1 = full left)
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


class NeuralController:
    def __init__(self, model, track, tracker):
        self.model, self.track, self.tracker = model.eval(), track, tracker
        self.throttle = self.brake = self.steer = 0.0

    def __call__(self, car, dt):
        obs = self.track.observation(car, self.tracker.progress)
        with torch.no_grad():
            self.throttle, self.brake, self.steer = self.model(obs).tolist()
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


def draw_track(view, track, centreline):
    def loop(points, colour, width):
        pygame.draw.lines(view.screen, colour, True, [view.to_screen(*p) for p in points], width)

    loop(track.inner, (220, 220, 220), 3)
    loop(track.outer, (220, 220, 220), 3)
    if centreline:
        loop(track.center, (90, 90, 110), 1)
    pygame.draw.line(view.screen, (240, 200, 30), view.to_screen(*track.inner[0]),
                     view.to_screen(*track.outer[0]), 6)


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


def draw_hud(screen, font, car, ctrl, tracker, mode):
    lines = [
        f"{car.speed * 3.6:6.0f} km/h",
        f"lat  {car.ay / G:+5.2f} g",
        f"long {car.ax / G:+5.2f} g",
        f"lap  {tracker.laps_completed + 1}   {(tracker.progress % 1.0) * 100:5.1f}%",
        f"progress {tracker.progress:.3f}",
        f"driver: {mode}  (N)",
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

    track = Track.test_circuit()
    car = F1Car()
    car.reset(*track.start_pose())
    tracker = LapTracker(track, car)
    keyboard = KeyboardController()
    neural = NeuralController(F1Net(), track, tracker)
    controller = keyboard
    centreline = True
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
                    car.reset(*track.start_pose())
                    tracker.reset(car)
                    keyboard.__init__()
                    skids.clear()
                elif event.key == pygame.K_n:
                    keyboard.__init__()
                    controller = neural if controller is keyboard else keyboard
                elif event.key == pygame.K_c:
                    centreline = not centreline

        throttle, brake, steer = controller(car, dt)
        car.step(throttle, brake, steer, dt)
        tracker.update(car)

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
        draw_track(view, track, centreline)
        for pt in skids:
            pygame.draw.circle(screen, (15, 15, 15), view.to_screen(*pt), 2)
        draw_car(view, car)
        draw_hud(screen, font, car, controller, tracker,
                 "neural net" if controller is neural else "keyboard")
        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()
