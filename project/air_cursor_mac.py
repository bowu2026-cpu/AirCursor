"""AirCursor: wrist-rotation cursor control and gesture clicking.

Input can be a Sensor Logger watch stream, a recorded watch folder, or phyphox.
The watch uses fist-and-release clicks; phyphox uses the original double wrist twist.

Watch rotation control needs no fixed starting angle. The legacy tilt control can be calibrated
by holding still and tilting in each direction. Watch and phone tilt calibrations are separate.

Usage:
  python air_cursor_mac.py --sensor-logger               Wear OS via Sensor Logger HTTP Push
  python air_cursor_mac.py --replay watch_data/<folder> --show  inspect recorded watch tilt
  python air_cursor_mac.py http://10.0.0.213              calibrate, then control the cursor
  python air_cursor_mac.py http://10.0.0.213 --saved      reuse the last calibration
  python air_cursor_mac.py http://10.0.0.213 --show       only print tilt angles
  python air_cursor_mac.py --replay pilot/B_twist [--dry]  play a recording (uses the saved calibration)
Options: --no-click turns clicking off; --print-click shows clicks without clicking;
--dry prints speeds without moving the mouse. Stop with Ctrl+C.
"""
import argparse
import csv
import json
import math
import os
import sys
import threading
import time
from collections import deque

import numpy as np
import requests

import click_model as cm
import watch_click_model as watch_click
import watch_source as ws

# ---------------- settings (tune these) ----------------
DEAD_ZONE_DEG = 4.0      # tilt smaller than this does not move the cursor
MAX_SPEED_SCREENS = 0.83  # speed cap in screen widths per second (1600 px/s on a 1920 px wide screen),
                          # so crossing the screen takes the same time on a laptop and a large monitor
GAMMA = 1.4              # >1: small tilts move slowly for precision, large tilts move fast
FULL_SPEED_AT = 0.6      # full speed at this fraction of the tilt shown during calibration
SMOOTH = 0.25            # 0..1, weight of the newest sample (lower = smoother but laggier)
POLL_HZ = 100            # control loop rate (cursor updates per second)
FETCH_HZ = 50            # requests per second to phyphox for its latest values (background thread)
SPEED_TAU_S = 0.08       # cursor speed eases toward the new value over about this long (smooth motion)
STALE_S = 0.5            # stop the cursor if no new sample arrives for this long
CAL_NEUTRAL_S = 3.0
CAL_HOLD_S = 2.5         # each direction: tilt and hold
CAL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibration.json")
# click placement: the twist itself moves the cursor a little, so the click goes back to where
# the cursor was before the twist began (the click fires partway through the twist)
CALM_RAD_S = 1.0         # rotation slower than this counts as calm (not part of the twist)
CALM_GAP_S = 0.25        # a calm stretch this long separates the twist from earlier motion
MAX_BACK_S = 2.5         # never place the click further back than this
AFTER_CLICK_S = 0.8      # keep the cursor still this long after a click (rest of the twist)
BUFFER_S = 4.0           # sensor history kept for the classifier
WATCH_SCREEN_WIDTHS_PER_RADIAN = 0.22
WATCH_ROTATION_DEAD_ZONE_RAD_S = 0.12
WATCH_ROTATION_MAX_RATE_RAD_S = 4.0
WATCH_ROTATION_TAU_S = 0.025
WATCH_ROTATION_MAX_GAP_S = 0.075
WATCH_STEERING_DEAD_ZONE_DEG = 2.5
WATCH_STEERING_FULL_SPEED_DEG = 19.0
WATCH_STEERING_MAX_SPEED = 1.0  # screen widths per second
WATCH_STEERING_CURVE = 1.6
WATCH_STEERING_RESPONSE_S = 0.055
WATCH_STEERING_STOP_S = 0.027
WATCH_PLAYBACK_HZ = 120
WATCH_PLAYBACK_PREROLL_S = 0.018
WATCH_PLAYBACK_MAX_BUFFER_S = 0.155
WATCH_TRACKPAD_SWEEP_X = (115.0, 105.0)  # left, right
WATCH_TRACKPAD_SWEEP_Y = (115.0, 105.0)  # up, down
WATCH_TRACKPAD_YAW_WEIGHT = 0.20
WATCH_TRACKPAD_START_RATE = 0.19
WATCH_TRACKPAD_STOP_RATE = 0.105
WATCH_TRACKPAD_START_S = 0.065
WATCH_TRACKPAD_START_ANGLE = math.radians(0.85)
WATCH_TRACKPAD_FILTER_S = 0.038
WATCH_TRACKPAD_CROSS_AXIS_FLOOR = 0.22
WATCH_TRACKPAD_DIAGONAL_RATIO = 0.55
WATCH_TRACKPAD_IMPULSE_WINDOW_S = 0.028
WATCH_TRACKPAD_IMPULSE_HOLD_S = 0.045
WATCH_TRACKPAD_IMPULSE_MIN = 1.9
WATCH_TRACKPAD_IMPULSE_RISE = 1.1
WATCH_TRACKPAD_RETURN_MIN = math.radians(4)
WATCH_TRACKPAD_RETURN_END = math.radians(1.5)
WATCH_TRACKPAD_PAUSE_S = 0.09
WATCH_TRACKPAD_REANCHOR_S = 0.42
WATCH_STROKE_CENTER_DEG = 1.8
WATCH_STROKE_TAU_S = 0.024
WATCH_ASSIST_MIN_DEG = 18.0
WATCH_ASSIST_TOLERANCE_DEG = 2.5
WATCH_ASSIST_HOLD_S = 0.35
WATCH_ASSIST_RAMP_S = 0.25
WATCH_ASSIST_SCREEN_SPEED = 0.45


# ---------------- small vector helpers ----------------
def unit(v):
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def sub(a, b):
    return [x - y for x, y in zip(a, b)]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def mean_unit(vs):
    return unit([sum(v[i] for v in vs) / len(vs) for i in range(3)])


def proj_deg(g, g0, u):
    """How far gravity has tilted from neutral along direction u, in degrees."""
    return math.degrees(math.asin(max(-1.0, min(1.0, dot(sub(g, g0), u)))))


def tilt_angles(ax, ay, az):
    """Pitch and roll in degrees (only for --show)."""
    return math.degrees(math.atan2(-ax, math.hypot(ay, az))), math.degrees(math.atan2(ay, az))


# ---------------- data sources ----------------
class LiveSource:
    """Latest accelerometer and gyroscope values from phyphox remote access (one small request per loop).
    The values are also kept as a short history for the click classifier."""

    def __init__(self, url):
        self.url = url.rstrip("/")
        if not self.url.startswith("http"):
            self.url = "http://" + self.url
        self.s = requests.Session()
        names = [b["name"] for b in self.s.get(self.url + "/config", timeout=5).json()["buffers"]]
        find = lambda k: next(n for n in names if n.lower() == k)
        self.keys = [find(k) for k in ("accx", "accy", "accz", "acc_time", "gyrox", "gyroy", "gyroz", "gyro_time")]
        self.s.get(self.url + "/control?cmd=start", timeout=5)   # same as pressing the play button
        self.A, self.G = deque(), deque()     # (t, x, y, z)
        self.lock = threading.Lock()
        self.new_a = False
        # fetching runs in the background, so a slow reply from the phone never stalls the cursor
        threading.Thread(target=self._fetch_loop, daemon=True).start()

    def _fetch_loop(self):
        while True:
            start = time.time()
            try:
                d = self.s.get(self.url + "/get?" + "&".join(self.keys), timeout=(0.5, 1.0)).json()["buffer"]
                v = [d[k]["buffer"][-1] if d[k]["buffer"] else None for k in self.keys]
            except (requests.RequestException, ValueError, KeyError):
                time.sleep(0.3)                      # network hiccup: keep the last data, retry shortly
                continue
            if None not in v:
                with self.lock:
                    for buf, row in ((self.A, v[3:4] + v[0:3]), (self.G, v[7:8] + v[4:7])):
                        if buf and row[0] < buf[-1][0]:  # recording was cleared: start over
                            buf.clear()
                        if not buf or row[0] > buf[-1][0]:
                            buf.append(tuple(row))
                            self.new_a |= buf is self.A
                        while buf and buf[-1][0] - buf[0][0] > BUFFER_S:
                            buf.popleft()
            time.sleep(max(0.0, 1 / FETCH_HZ - (time.time() - start)))   # at most FETCH_HZ requests/s

    def read(self):
        """Returns (ax, ay, az, is_new) or None if there is no data yet. Never waits for the network."""
        with self.lock:
            if not self.A:
                return None
            new, self.new_a = self.new_a, False
            return (*self.A[-1][1:], new)

    def recent(self):
        """Sensor history as arrays: (t_acc, acc, t_gyr, gyr)."""
        with self.lock:
            A, G = np.array(self.A).reshape(-1, 4), np.array(self.G).reshape(-1, 4)
        return A[:, 0], A[:, 1:], G[:, 0], G[:, 1:]


class ReplaySource:
    """Plays a recorded phyphox folder (Accelerometer.csv + Gyroscope.csv) back in real time."""

    def __init__(self, folder):
        if folder.lower().endswith(".csv"):
            folder = os.path.dirname(folder)
        load = lambda f: np.array([[float(x) for x in r[:4]] for r in list(csv.reader(open(os.path.join(folder, f))))[1:] if r])
        self.A, self.G = load("Accelerometer.csv"), load("Gyroscope.csv")
        self.t0 = time.time()

    def _now(self):
        t = time.time() - self.t0 + self.A[0, 0]
        if t > self.A[-1, 0]:
            raise KeyboardInterrupt  # end of recording
        return t

    def read(self):
        i = max(0, np.searchsorted(self.A[:, 0], self._now(), side="right") - 1)
        return (*self.A[i, 1:], True)

    def recent(self):
        t = self._now()
        a = self.A[(self.A[:, 0] > t - BUFFER_S) & (self.A[:, 0] <= t)]
        g = self.G[(self.G[:, 0] > t - BUFFER_S) & (self.G[:, 0] <= t)]
        return a[:, 0], a[:, 1:], g[:, 0], g[:, 1:]


def wait_for_data(src, watch=False, gyro_only=False):
    hint = "start Sensor Logger Wrist Motion" if watch else "press the play button in phyphox"
    ready = (lambda: len(src.watch_history()[1]) >= 2) if gyro_only else (lambda: src.read() is not None)
    while not ready():
        print(f"Waiting for data... ({hint})", end="\r")
        time.sleep(0.3)


# ---------------- calibration ----------------
def collect(src, seconds, msg, *, watch=False):
    """Gravity directions (unit vectors) over the last 60% of the window, after the user has settled."""
    while True:
        print(msg)
        samples, start = [], time.time()
        end = start + seconds
        while time.time() < end:
            r = src.read()
            if r and time.time() > start + 0.4 * seconds and (not watch or r[3]):
                samples.append(unit(r[:3]))
            print(f"   {end - time.time():4.1f} s ", end="\r")
            time.sleep(1 / POLL_HZ)
        print()
        if samples:
            return mean_unit(samples)
        if not watch:
            raise ValueError("No samples during calibration. Check the sensor stream and start again.")
        print("Watch data paused. Keep Sensor Logger recording. This pose will restart when data returns.")
        wait_for_data(src, watch=True)


def calibrate(src, path=CAL_FILE, dead_zone=DEAD_ZONE_DEG, *, watch=False):
    poses = {
        "neutral": (CAL_NEUTRAL_S, "1/5  Hold your arm in a comfortable neutral pose and keep still."),
        "right": (CAL_HOLD_S, "2/5  Roll the forearm wearing the sensor to the RIGHT and hold."),
        "left": (CAL_HOLD_S, "3/5  Roll the forearm wearing the sensor to the LEFT and hold."),
        "up": (CAL_HOLD_S, "4/5  Tilt your forearm UP at the elbow and hold."),
        "down": (CAL_HOLD_S, "5/5  Tilt your forearm DOWN at the elbow and hold."),
    }
    if not watch:
        input("\nCalibration. Wear the device as during use, then press Enter to start.")
    else:
        print("\nWatch calibration. Keep Sensor Logger recording throughout the five poses.")
    pending = list(poses)
    gravity = {}
    while True:
        for pose in pending:
            duration, instruction = poses[pose]
            if watch:
                input(f"\n{instruction}\nPress Enter with your other hand when ready: ")
            gravity[pose] = collect(src, duration, instruction, watch=watch)

        g0, gr, gl, gu, gd = (gravity[pose] for pose in poses)
        ux = unit(sub(gr, gl))                    # screen right
        uy = unit(sub(gd, gu))                    # screen down
        uy = unit(sub(uy, [dot(uy, ux) * x for x in ux]))
        cal = {"g0": g0, "ux": ux, "uy": uy,
               "right": proj_deg(gr, g0, ux), "left": -proj_deg(gl, g0, ux),
               "down": proj_deg(gd, g0, uy), "up": -proj_deg(gu, g0, uy)}
        print("Tilt reached: right %.0f, left %.0f, up %.0f, down %.0f degrees"
              % (cal["right"], cal["left"], cal["up"], cal["down"]))
        pending = [pose for pose in ("right", "left", "up", "down") if cal[pose] <= dead_zone]
        if not watch or not pending:
            break
        print("Repeat these directions with a clearer tilt: " + ", ".join(pending))
    weak = [k for k in ("right", "left", "up", "down") if cal[k] < dead_zone + 5]
    if weak:
        print("Warning: hardly any tilt for " + ", ".join(weak) + ". Run again and tilt further.")
    with open(path, "w") as f:
        json.dump(cal, f, indent=1)
    return cal


def load_calibration(path=CAL_FILE):
    with open(path) as f:
        cal = json.load(f)
    print("Using saved calibration: right %.0f, left %.0f, up %.0f, down %.0f degrees"
          % (cal["right"], cal["left"], cal["up"], cal["down"]))
    return cal


# ---------------- click detection ----------------
class Clicker:
    """Runs the click classifier on the latest window every STEP_S of sensor time.
    Every window is logged to logs/<start time>.csv so problems can be looked at afterwards."""

    def __init__(self, src):
        import joblib
        self.src = src
        self.model = joblib.load(cm.MODEL_FILE)
        self.model.n_jobs = 1             # one window at a time: threads only add overhead (27 ms -> 9 ms)
        self.det = cm.Detector()
        self.next_t = None
        self.p = 0.0
        self.skipped = 0
        log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
        os.makedirs(log_dir, exist_ok=True)
        self.log = open(os.path.join(log_dir, time.strftime("%Y%m%d_%H%M%S") + ".csv"), "w", buffering=1)
        self.log.write("wall_time,sensor_time,p,fired,gyro_speed,acc_samples,gyro_samples,skipped\n")

    def update(self):
        """Returns (fired, sensor_time, gyro_speed_now)."""
        ta, a, tg, g = self.src.recent()
        if len(ta) < 2 or len(tg) < 2:
            return False, None, 0.0
        now = min(ta[-1], tg[-1])
        speed = float(np.linalg.norm(g[tg > now - 0.1], axis=1).max(initial=0.0))
        fired = False
        if self.next_t is None or now < self.next_t - 5.0:
            self.next_t = now
        if now - self.next_t > 0.5:      # fell behind (slow loop): skip old windows instead of lagging
            self.skipped += int((now - self.next_t) / cm.STEP_S)
            self.next_t = now
        while now >= self.next_t:
            t0 = self.next_t - cm.WIN_S
            if t0 >= max(ta[0], tg[0]):
                _, A, G = cm.resample(ta, a, tg, g, t0, self.next_t)
                self.p = self.model.predict_proba(cm.features(A, G)[None])[0, 1]
                f = self.det.step(self.next_t, self.p)
                fired |= f
                n_a = int((ta > t0).sum())
                n_g = int((tg > t0).sum())
                self.log.write(f"{time.time():.3f},{self.next_t:.3f},{self.p:.3f},{int(f)},{speed:.2f},"
                               f"{n_a},{n_g},{self.skipped}\n")
            self.next_t += cm.STEP_S
        return fired, now, speed


# ---------------- control ----------------
def axis_speed(dev, reach_pos, reach_neg, dead_zone=DEAD_ZONE_DEG):
    """Signed speed in px/s: dead zone, then a power curve up to the speed cap.
    Full speed at FULL_SPEED_AT of the tilt reached in that direction during calibration."""
    a = abs(dev)
    if a < dead_zone:
        return 0.0
    full = max(dead_zone + 5.0, FULL_SPEED_AT * (reach_pos if dev > 0 else reach_neg))
    r = min((a - dead_zone) / (full - dead_zone), 1.0)
    return math.copysign(r ** GAMMA * MAX_SPEED_SCREENS * SCREEN_W, dev)


def screen_size():
    """Main display size in pointer coordinates, with a fallback for headless replay.
    No tkinter: the Tk bundled with macOS's Python 3.9 aborts the whole program on newer macOS."""
    try:
        if os.name == "nt":
            import ctypes
            width = ctypes.windll.user32.GetSystemMetrics(0)
            height = ctypes.windll.user32.GetSystemMetrics(1)
        elif sys.platform == "darwin":
            import Quartz                                         # installed together with pynput
            size = Quartz.CGDisplayBounds(Quartz.CGMainDisplayID()).size
            width, height = int(size.width), int(size.height)
        else:
            return 1920, 1080
        if width > 0 and height > 0:
            return width, height
    except Exception:
        pass
    return 1920, 1080


SCREEN_W, SCREEN_H = screen_size()


def show_angles(src):
    while True:
        r = src.read()
        if r:
            p, ro = tilt_angles(*r[:3])
            print(f"pitch {p:+7.1f}   roll {ro:+7.1f}     ", end="\r")
        time.sleep(1 / POLL_HZ)


def twist_start_position(history, now):
    """Cursor position just before the current twist began: walk back from now until the wrist
    had been calm (slow rotation) for CALM_GAP_S, and take the position at that point."""
    calm_end = None                   # (time, position) where the latest calm stretch ended
    for t, pos, speed in reversed(history):
        if now - t > MAX_BACK_S:
            return calm_end[1] if calm_end else pos
        if speed < CALM_RAD_S:
            if calm_end is None:
                calm_end = (t, pos)
            if calm_end[0] - t >= CALM_GAP_S:
                return calm_end[1]
        else:
            calm_end = None
    return history[0][1] if history else None


def watch_motion_gain(angular_speed):
    blend = max(0.0, min(1.0, (angular_speed - 0.55) / 2.15))
    return 0.85 + 1.85 * blend * blend * (3 - 2 * blend)


class WatchRotation:
    """Integrate deliberate wrist rotations at the watch's sample rate."""

    def __init__(self, pixels_per_radian, accelerated=False):
        self.pixels_per_radian = pixels_per_radian
        self.accelerated = accelerated
        self.stamp = None
        self.filtered_x = self.filtered_y = 0.0

    def advance(self, samples):
        """Integrate timestamped motion for the original relative mode."""
        dx = dy = 0.0
        for dt, vx, vy in self.motion(samples):
            dx += vx * dt
            dy += vy * dt
        return dx, dy

    def motion(self, samples):
        """Yield each measured interval as duration and cursor velocity."""
        for stamp, roll, pitch, yaw in samples:
            dt = 0.0 if self.stamp is None else stamp - self.stamp
            self.stamp = stamp
            if not 0 < dt <= WATCH_ROTATION_MAX_GAP_S:
                self.filtered_x = self.filtered_y = 0.0
                yield 0.0, 0.0, 0.0  # signal a discontinuity to the playback queue
                continue
            # Positive roll matches the legacy right direction. Clockwise rotation
            # viewed from above a level watch has negative yaw.
            horizontal = roll - yaw
            weight = -math.expm1(-dt / WATCH_ROTATION_TAU_S)
            self.filtered_x += weight * (horizontal - self.filtered_x)
            self.filtered_y += weight * (pitch - self.filtered_y)
            gain = 1.0
            if self.accelerated:
                gain = watch_motion_gain(math.hypot(self.filtered_x, self.filtered_y))
            scale = self.pixels_per_radian * gain
            yield dt, self._deliberate_rate(self.filtered_x) * scale, self._deliberate_rate(self.filtered_y) * scale

    @staticmethod
    def _deliberate_rate(rate):
        magnitude = max(0.0, abs(rate) - WATCH_ROTATION_DEAD_ZONE_RAD_S)
        return math.copysign(min(magnitude, WATCH_ROTATION_MAX_RATE_RAD_S), rate)


class WatchSteering:
    """Convert the watch's orientation relative to its starting pose into cursor velocity."""

    def __init__(self, screen_width, gain):
        self.top_speed = screen_width * WATCH_STEERING_MAX_SPEED
        self.gain = gain
        self.neutral = None
        self.stamp = None
        self.target_x = self.target_y = 0.0
        self.speed_x = self.speed_y = 0.0

    def advance(self, sample, dt):
        if sample is None:
            self.neutral = self.stamp = None
            self.speed_x = self.speed_y = self.target_x = self.target_y = 0.0
            return 0.0, 0.0
        stamp, *orientation = sample
        if stamp != self.stamp:
            orientation = unit(orientation)
            if self.stamp is None or not 0 < stamp - self.stamp <= ws.ORIENTATION_TIMEOUT_S:
                self.neutral = orientation
                self.speed_x = self.speed_y = 0.0
            self.stamp = stamp
            dx, dy = watch_rotation_axes(self.neutral, orientation)
            vx, vy = self._axis_speed(dx), self._axis_speed(dy)
            cap = max(1.0, math.hypot(vx, vy) / self.top_speed)
            self.target_x, self.target_y = vx / cap, vy / cap

        # Keep moving at the most recent target velocity between incoming batches.
        # Braking through neutral is quicker than accelerating.
        dt = min(dt, 2 / POLL_HZ)
        self.speed_x = self._ease(self.speed_x, self.target_x, dt)
        self.speed_y = self._ease(self.speed_y, self.target_y, dt)
        return self.speed_x * dt, self.speed_y * dt

    def _axis_speed(self, angle):
        span = WATCH_STEERING_FULL_SPEED_DEG - WATCH_STEERING_DEAD_ZONE_DEG
        amount = max(0.0, abs(angle) - WATCH_STEERING_DEAD_ZONE_DEG) * self.gain / span
        return math.copysign(self.top_speed * min(1.0, amount) ** WATCH_STEERING_CURVE, angle)

    @staticmethod
    def _ease(speed, target, dt):
        tau = WATCH_STEERING_STOP_S if abs(target) < abs(speed) or speed * target < 0 else WATCH_STEERING_RESPONSE_S
        speed += -math.expm1(-dt / tau) * (target - speed)
        return 0.0 if target == 0 and abs(speed) < 4 else speed


def watch_rotation_axes(neutral, current):
    # Relative quaternion: conjugate(neutral) * current. q and -q encode the same pose.
    aw, ax, ay, az = neutral
    bw, bx, by, bz = current
    w = dot(neutral, current)
    x = aw * bx - bw * ax - ay * bz + az * by
    y = aw * by - bw * ay - az * bx + ax * bz
    z = aw * bz - bw * az - ax * by + ay * bx
    length = math.hypot(x, y, z)
    if length < 1e-8:
        return 0.0, 0.0
    scale = math.copysign(math.degrees(2 * math.atan2(length, abs(w))) / length, w)
    return scale * (x - z), scale * y


class WatchMotionPlayback:
    """Play watch samples at their captured cadence, even when they arrive in batches."""

    def __init__(self):
        self.intervals = deque()
        self.buffered_s = 0.0
        self.preroll_s = 0.0

    def advance(self, measured, dt):
        for duration, vx, vy in measured:
            if duration == 0:
                self.intervals.clear()
                self.buffered_s = 0.0
                continue
            if not self.intervals:
                self.preroll_s = WATCH_PLAYBACK_PREROLL_S
            self.intervals.append((duration, vx, vy))
            self.buffered_s += duration

        # Drop old motion after a delayed burst rather than speeding it up to catch up.
        excess = self.buffered_s - WATCH_PLAYBACK_MAX_BUFFER_S
        if excess > 0:
            self._consume(excess)
        waiting = min(self.preroll_s, dt)
        self.preroll_s -= waiting
        return self._consume(dt - waiting)

    def _consume(self, dt):
        dx = dy = 0.0
        while dt > 0 and self.intervals:
            duration, vx, vy = self.intervals[0]
            elapsed = min(dt, duration)
            dx += vx * elapsed
            dy += vy * elapsed
            dt -= elapsed
            self.buffered_s -= elapsed
            if elapsed == duration:
                self.intervals.popleft()
            else:
                self.intervals[0] = (duration - elapsed, vx, vy)
        if not self.intervals:
            self.buffered_s = 0.0
        return dx, dy


class WatchTrackpadAxis:
    """Use a pause followed by a wrist return as a touchpad-style lift."""

    def __init__(self):
        self.stroke = 0.0
        self.idle = 0.0
        self.return_direction = 0.0
        self.moving = False
        self.pending_angle = 0.0
        self.pending_time = 0.0

    def _movement_rate(self, rate, other_rate, dt):
        # Use separate start and stop thresholds so slow adjustments don't repeatedly stall.
        cross_axis_floor = WATCH_TRACKPAD_CROSS_AXIS_FLOOR * abs(other_rate)
        if abs(rate) <= max(WATCH_TRACKPAD_STOP_RATE, cross_axis_floor):
            self.moving = False
            self.pending_angle = self.pending_time = 0.0
            return 0.0
        if self.moving:
            return rate
        if rate * self.pending_angle < 0:
            self.pending_angle = self.pending_time = 0.0
        self.pending_angle += rate * dt
        self.pending_time += dt
        fast_start = abs(rate) >= max(WATCH_TRACKPAD_START_RATE, cross_axis_floor)
        steady_start = abs(self.pending_angle) >= WATCH_TRACKPAD_START_ANGLE
        self.moving = self.pending_time >= WATCH_TRACKPAD_START_S and (fast_start or steady_start)
        return rate if self.moving else 0.0

    def advance(self, rate, other_rate, dt):
        angle = self._movement_rate(rate, other_rate, dt) * dt
        if not angle:
            self.idle += dt
            near_start = self.return_direction and abs(self.stroke) <= WATCH_TRACKPAD_RETURN_END
            if self.idle >= WATCH_TRACKPAD_REANCHOR_S or (near_start and self.idle >= WATCH_TRACKPAD_PAUSE_S):
                self.stroke = 0.0
                self.return_direction = 0.0
            return 0.0

        paused = self.idle >= WATCH_TRACKPAD_PAUSE_S
        self.idle = 0.0
        opposite = angle * self.stroke < 0.0
        if opposite and paused and abs(self.stroke) >= WATCH_TRACKPAD_RETURN_MIN:
            self.return_direction = math.copysign(1.0, angle)
        if self.return_direction:
            if angle * self.return_direction > 0:
                remaining = self.stroke + angle
                beyond_start = remaining * self.return_direction - WATCH_TRACKPAD_RETURN_END
                if beyond_start <= 0:
                    self.stroke = remaining
                    return 0.0
                self.stroke = math.copysign(beyond_start, angle)
                self.return_direction = 0.0
                return self.stroke
            self.stroke = 0.0
            self.return_direction = 0.0
        elif opposite:
            self.stroke = 0.0
        self.stroke += angle
        return angle


class WatchTrackpad:
    """Map relative gyro angles to pointer travel, with a fixed gain for each direction."""

    def __init__(self, screen_width, screen_height, gain, steering=None):
        self.steering = steering  # optional learned mapping from gyro rates to screen axes
        self.x_scale = tuple(screen_width * gain / math.radians(sweep) for sweep in WATCH_TRACKPAD_SWEEP_X)
        self.y_scale = tuple(screen_height * gain / math.radians(sweep) for sweep in WATCH_TRACKPAD_SWEEP_Y)
        self.playback = WatchMotionPlayback()
        self.stamp = None
        self.bias_x = self.bias_y = 0.0
        self.speed_x = self.speed_y = 0.0
        self.calibration = 0.0
        self.acceleration = deque(maxlen=96)
        self.brake_until = -math.inf
        self.x = WatchTrackpadAxis()
        self.y = WatchTrackpadAxis()

    def advance(self, samples, dt, acceleration=()):
        self.acceleration.extend((stamp, math.hypot(x, y, z)) for stamp, x, y, z in acceleration)
        return self.playback.advance(self.motion(samples), min(dt, 2 / WATCH_PLAYBACK_HZ))

    @staticmethod
    def _cross_axis_weight(rate, other_rate):
        """Fade off-axis motion smoothly before accepting a deliberate diagonal."""
        magnitude, other = abs(rate), abs(other_rate)
        if magnitude >= WATCH_TRACKPAD_DIAGONAL_RATIO * other:
            return 1.0
        span = WATCH_TRACKPAD_DIAGONAL_RATIO - WATCH_TRACKPAD_CROSS_AXIS_FLOOR
        blend = max(0.0, (magnitude / other - WATCH_TRACKPAD_CROSS_AXIS_FLOOR) / span)
        return blend * blend * (3.0 - 2.0 * blend)

    def motion(self, samples):
        for stamp, roll, pitch, yaw in samples:
            elapsed = 0.0 if self.stamp is None else stamp - self.stamp
            self.stamp = stamp
            if not 0 < elapsed <= WATCH_ROTATION_MAX_GAP_S:
                self.speed_x = self.speed_y = 0.0
                self.brake_until = -math.inf
                self.x = WatchTrackpadAxis()
                self.y = WatchTrackpadAxis()
                if self.steering is not None:
                    self.steering.reset()
                yield 0.0, 0.0, 0.0
                continue

            if self.steering is None:
                horizontal, vertical = roll - WATCH_TRACKPAD_YAW_WEIGHT * yaw, pitch
            else:
                horizontal, vertical = self.steering.project(elapsed, roll, pitch, yaw)
            if self.calibration < .22:
                if math.hypot(roll, pitch, yaw) < .18:
                    self.calibration += elapsed
                    weight = elapsed / self.calibration
                    self.bias_x += weight * (horizontal - self.bias_x)
                    self.bias_y += weight * (vertical - self.bias_y)
                    yield elapsed, 0.0, 0.0
                    continue
                self.calibration = .22

            horizontal, vertical = horizontal - self.bias_x, vertical - self.bias_y
            if math.hypot(horizontal, vertical, yaw) < WATCH_TRACKPAD_STOP_RATE:
                correction = -math.expm1(-elapsed / 1.2)
                self.bias_x += correction * horizontal
                self.bias_y += correction * vertical
            weight = -math.expm1(-elapsed / WATCH_TRACKPAD_FILTER_S)
            self.speed_x += weight * (horizontal - self.speed_x)
            self.speed_y += weight * (vertical - self.speed_y)
            if self._brake_for_impulse(stamp):
                self.x.advance(0.0, 0.0, elapsed)
                self.y.advance(0.0, 0.0, elapsed)
                yield elapsed, 0.0, 0.0
                continue
            dx = self.x.advance(self.speed_x, self.speed_y, elapsed)
            dy = self.y.advance(self.speed_y, self.speed_x, elapsed)
            dx *= self._cross_axis_weight(self.speed_x, self.speed_y)
            dy *= self._cross_axis_weight(self.speed_y, self.speed_x)
            vx = dx * (self.x_scale[1] if dx > 0 else self.x_scale[0]) / elapsed
            vy = dy * (self.y_scale[1] if dy > 0 else self.y_scale[0]) / elapsed
            yield elapsed, vx, vy

    def _brake_for_impulse(self, stamp):
        while self.acceleration and self.acceleration[0][0] < stamp - WATCH_TRACKPAD_IMPULSE_WINDOW_S:
            self.acceleration.popleft()
        # Linear acceleration is only a veto for a short jolt. A sustained wrist
        # turn remains eligible to move, and acceleration never generates motion.
        if not (self.x.moving or self.y.moving):
            threshold = max(WATCH_TRACKPAD_IMPULSE_MIN, 2.1 * math.hypot(self.speed_x, self.speed_y))
            low, peak, peak_at = math.inf, 0.0, stamp
            for at, magnitude in self.acceleration:
                if at > stamp + WATCH_TRACKPAD_IMPULSE_WINDOW_S:
                    break
                low = min(low, magnitude)
                if magnitude > peak:
                    peak, peak_at = magnitude, at
            if peak >= threshold and peak - low >= WATCH_TRACKPAD_IMPULSE_RISE:
                self.brake_until = max(self.brake_until, peak_at + WATCH_TRACKPAD_IMPULSE_HOLD_S)
        return stamp < self.brake_until


class WatchStroke:
    """Move while turning away from neutral, then ignore the return to neutral."""

    def __init__(self, screen_width, gain):
        self.pixels_per_radian = screen_width * WATCH_SCREEN_WIDTHS_PER_RADIAN * gain
        self.playback = WatchMotionPlayback()
        self.neutral = None
        self.stamp = None
        self.angle_x = self.angle_y = 0.0
        self.frontier_x = self.frontier_y = 0.0

    def advance(self, samples, dt):
        return self.playback.advance(self.motion(samples), min(dt, 2 / WATCH_PLAYBACK_HZ))

    def motion(self, samples):
        for stamp, *orientation in samples:
            orientation = unit(orientation)
            elapsed = 0.0 if self.stamp is None else stamp - self.stamp
            self.stamp = stamp
            if not 0 < elapsed <= WATCH_ROTATION_MAX_GAP_S:
                self.neutral = orientation
                self.angle_x = self.angle_y = self.frontier_x = self.frontier_y = 0.0
                yield 0.0, 0.0, 0.0
                continue

            x, y = watch_rotation_axes(self.neutral, orientation)
            weight = -math.expm1(-elapsed / WATCH_STROKE_TAU_S)
            change_x = weight * (x - self.angle_x)
            change_y = weight * (y - self.angle_y)
            self.angle_x += change_x
            self.angle_y += change_y
            self.frontier_x, dx = self._outward(self.frontier_x, self.angle_x)
            self.frontier_y, dy = self._outward(self.frontier_y, self.angle_y)
            vx = math.radians(dx) / elapsed
            vy = math.radians(dy) / elapsed
            angular_speed = math.radians(math.hypot(change_x, change_y)) / elapsed
            scale = self.pixels_per_radian * watch_motion_gain(angular_speed)
            cap = max(1.0, math.hypot(vx, vy) / WATCH_ROTATION_MAX_RATE_RAD_S)
            yield elapsed, vx * scale / cap, vy * scale / cap

    @staticmethod
    def _outward(frontier, angle):
        distance = abs(angle) - WATCH_STROKE_CENTER_DEG
        if distance <= 0:
            return 0.0, 0.0
        previous = abs(frontier) if frontier * angle > 0 else 0.0
        furthest = max(previous, distance)
        return math.copysign(furthest, angle), math.copysign(furthest - previous, angle)


class WatchHybrid:
    """Pace relative movement between packets and add travel only during a deliberate hold."""

    def __init__(self, screen_width, gain, hold_assist=False):
        self.rotation = WatchRotation(screen_width * WATCH_SCREEN_WIDTHS_PER_RADIAN * gain, accelerated=True)
        self.hold_assist = hold_assist
        self.top_assist_speed = screen_width * WATCH_ASSIST_SCREEN_SPEED
        self.playback = WatchMotionPlayback()
        self.neutral = self.stamp = None
        self.hold_pose = None
        self.hold_start = 0.0
        self.assist_x = self.assist_y = 0.0
        self.assist_ramp = 0.0

    def advance(self, samples, orientation, dt):
        dt = min(dt, 2 / WATCH_PLAYBACK_HZ)
        dx, dy = self.playback.advance(self.rotation.motion(samples), dt)
        if self.hold_assist:
            self._update_assist(orientation)
        if self.assist_x or self.assist_y:
            self.assist_ramp = min(1.0, self.assist_ramp + dt / WATCH_ASSIST_RAMP_S)
        else:
            self.assist_ramp = 0.0
        return dx + self.assist_x * self.assist_ramp * dt, dy + self.assist_y * self.assist_ramp * dt

    def _update_assist(self, sample):
        if sample is None:
            self.neutral = self.stamp = self.hold_pose = None
            self.assist_x = self.assist_y = 0.0
            return
        stamp, *quaternion = sample
        if stamp == self.stamp:
            return
        quaternion = unit(quaternion)
        if self.stamp is None or not 0 < stamp - self.stamp <= ws.ORIENTATION_TIMEOUT_S:
            self.neutral = quaternion
            self.hold_pose = None
        self.stamp = stamp
        x, y = watch_rotation_axes(self.neutral, quaternion)
        angle = math.hypot(x, y)
        self.assist_x = self.assist_y = 0.0
        if angle < WATCH_ASSIST_MIN_DEG:
            self.hold_pose = None
            return
        if self.hold_pose is None or math.dist(self.hold_pose, (x, y)) > WATCH_ASSIST_TOLERANCE_DEG:
            self.hold_pose = (x, y)
            self.hold_start = stamp
        if stamp - self.hold_start >= WATCH_ASSIST_HOLD_S:
            speed = self.top_assist_speed
            self.assist_x, self.assist_y = speed * x / angle, speed * y / angle


def control_watch_movement(src, dry, clicker, print_click, gain, mode, hold_assist):
    mouse = None
    if not dry:
        from pynput.mouse import Button, Controller
        mouse = Controller()
    carry_x = carry_y = 0.0
    n_clicks = 0
    if mode == "trackpad":
        rotation = WatchTrackpad(SCREEN_W, SCREEN_H, gain)
        print("Gyroscope trackpad. Turn to move. Pause briefly before returning your wrist.")
    elif mode == "learned":
        import watch_motion_model

        rotation = WatchTrackpad(SCREEN_W, SCREEN_H, gain, watch_motion_model.load())
        print("Learned trackpad. A trained model picks the horizontal or vertical axis for each wrist turn.")
    elif mode == "stroke":
        rotation = WatchStroke(SCREEN_W, gain)
        print("Watch stroke steering. Turn outward to move; return to neutral without moving the cursor.")
    elif mode == "hybrid":
        rotation = WatchHybrid(SCREEN_W, gain, hold_assist)
        print("Hybrid watch steering. Turn slowly for precision and quickly to move farther.")
        if hold_assist:
            print("Hold a deliberate turn for travel assistance.")
    elif mode == "continuous":
        rotation = WatchSteering(SCREEN_W, gain)
        print("Continuous watch steering. Hold a small turn to travel; return to the starting pose to stop.")
    else:
        rotation = WatchRotation(SCREEN_W * WATCH_SCREEN_WIDTHS_PER_RADIAN * gain)
        print("Steering by wrist rotation. Stop rotating to stop the cursor.")
    print("Ctrl+C to quit.")
    frequency = WATCH_PLAYBACK_HZ if mode in ("trackpad", "learned", "stroke", "hybrid") else POLL_HZ
    last = time.monotonic()
    while True:
        start = time.monotonic()
        if mode in ("trackpad", "learned"):
            samples = src.read_rotation()
            dx, dy = rotation.advance(samples, start - last, src.read_steering_acceleration() if clicker else ())
        elif mode == "stroke":
            dx, dy = rotation.advance(src.read_orientation_samples(), start - last)
        elif mode == "hybrid":
            orientation = src.read_orientation() if hold_assist else None
            dx, dy = rotation.advance(src.read_rotation(), orientation, start - last)
        elif mode == "continuous":
            sample = src.read_orientation()
            if sample is None:
                carry_x = carry_y = 0.0
            dx, dy = rotation.advance(sample, start - last)
        else:
            dx, dy = rotation.advance(src.read_rotation())
        last = start
        carry_x += dx
        carry_y += dy
        if mode in ("trackpad", "learned", "stroke") and mouse:
            # CoreGraphics accepts fractional coordinates. Accumulate very small steps
            # to avoid posting events for sensor noise below visible movement.
            mx, my = (carry_x, carry_y) if math.hypot(carry_x, carry_y) >= 0.125 else (0, 0)
        else:
            mx, my = int(carry_x), int(carry_y)
        carry_x -= mx
        carry_y -= my
        if mx or my:
            if mouse:
                mouse.move(mx, my)
            elif dry:
                print(f"move x {mx:+d} y {my:+d}")
        if clicker:
            try:
                fired, _, _ = clicker.update()
            except Exception as error:
                print(f"\nclick detection error: {error}")
                fired = False
            if fired:
                n_clicks += 1
                if mouse and not print_click:
                    mouse.click(Button.left)
                print(f"\nCLICK {n_clicks}" + (" (not sent)" if print_click or not mouse else ""))
        time.sleep(max(0.0, 1 / frequency - (time.monotonic() - start)))


def control(src, cal, dry, clicker, print_click, *, watch=False, dead_zone=DEAD_ZONE_DEG):
    mouse = None
    if not dry:
        from pynput.mouse import Button, Controller
        mouse = Controller()
    g = None
    carry_x = carry_y = cur_vx = cur_vy = 0.0
    last_new = last_loop = time.time()
    history = deque()                 # (wall time, cursor position, rotation speed), to place the click
    still_until, n_clicks, next_status = 0.0, 0, 0.0
    print(f"Screen {SCREEN_W} px wide: top speed {MAX_SPEED_SCREENS * SCREEN_W:.0f} px/s.")
    gesture = "make and release a fist" if watch else "twist twice quickly"
    click_hint = f" {gesture.capitalize()} to click." if clicker else ""
    print(f"Controlling the cursor. Return to neutral to stop it.{click_hint} Ctrl+C to quit.")
    while True:
        now = time.time()
        dt, last_loop = now - last_loop, now
        r = src.read()
        stale_s, speed_scale = getattr(src, "timing", (STALE_S, 1.0)) if watch else (STALE_S, 1.0)
        if r and r[3]:
            if watch and now - last_new > STALE_S:
                # Use a new pose directly if several sensor updates arrived together.
                g = None
            last_new = now
            new = unit(r[:3])
            g = new if g is None else unit([a + SMOOTH * (b - a) for a, b in zip(g, new)])
        dx_deg = dy_deg = vx = vy = 0.0
        if g is not None and now - last_new <= stale_s:
            dx_deg = proj_deg(g, cal["g0"], cal["ux"])
            dy_deg = proj_deg(g, cal["g0"], cal["uy"])
            vx = speed_scale * axis_speed(dx_deg, cal["right"], cal["left"], dead_zone)
            vy = speed_scale * axis_speed(dy_deg, cal["down"], cal["up"], dead_zone)
        if now < still_until:                                 # just clicked: let the twist finish
            vx = vy = 0.0
        # ease the actual speed toward the target: new samples arrive ~36 times a second, and jumping
        # straight to each new speed makes the motion look stepped
        k = 1.0 - math.exp(-dt / SPEED_TAU_S)
        cur_vx += k * (vx - cur_vx)
        cur_vy += k * (vy - cur_vy)
        if vx == 0.0 and abs(cur_vx) < 20:                  # settle fully at rest
            cur_vx = 0.0
        if vy == 0.0 and abs(cur_vy) < 20:
            cur_vy = 0.0
        carry_x += cur_vx * dt
        carry_y += cur_vy * dt
        mx, my = int(carry_x), int(carry_y)
        carry_x -= mx
        carry_y -= my
        if mouse and (mx or my):
            mouse.move(mx, my)

        fired, speed = False, 0.0
        if clicker:
            try:
                fired, _, speed = clicker.update()
            except Exception as e:                  # never let the classifier stop the cursor
                print(f"\nclick detection error: {e}")
        if mouse and not watch:
            history.append((now, mouse.position, speed))
            while history and history[0][0] < now - 3.0:
                history.popleft()
        if fired:
            n_clicks += 1
            if mouse and not print_click:
                aim = None if watch else twist_start_position(history, now)
                if aim is not None:
                    mouse.position = aim
                    # macOS applies the move a few ms later, and pynput clicks at the position it reads
                    # back; clicking right away would hit where the twist had carried the cursor
                    deadline = time.time() + 0.1
                    while time.time() < deadline and math.dist(mouse.position, aim) > 2:
                        time.sleep(0.005)
                mouse.click(Button.left)
            print(f"\nCLICK {n_clicks}" + (" (not sent)" if print_click or not mouse else ""))
            if not watch:
                still_until = now + AFTER_CLICK_S

        if now >= next_status:                     # status line 10 times a second is enough
            next_status = now + 0.1
            state = "NO DATA" if now - last_new > stale_s else ""
            p = f" | click p {clicker.p:.2f}" if clicker else ""
            print(f"tilt x {dx_deg:+6.1f}  y {dy_deg:+6.1f} | speed x {vx:+5.0f} y {vy:+5.0f}{p} {state}     ",
                  end="\r", flush=True)
        time.sleep(max(0.0, 1 / POLL_HZ - (time.time() - now)))


def disable_quick_edit():
    """Windows console: a mouse click in the terminal starts text selection (QuickEdit), which pauses
    the program at its next print, so the cursor freezes. Our own clicks can land on the terminal."""
    if os.name != "nt":
        return
    import ctypes
    k = ctypes.windll.kernel32
    h = k.GetStdHandle(-10)                   # console input
    mode = ctypes.c_uint32()
    if k.GetConsoleMode(h, ctypes.byref(mode)):
        k.SetConsoleMode(h, (mode.value & ~0x0040) | 0x0080)   # QuickEdit off, extended flags on


def main():
    disable_quick_edit()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url", nargs="?", default="http://10.0.0.213")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--replay", help="Sensor Logger watch or phyphox recording folder")
    mode.add_argument("--sensor-logger", action="store_true", help="listen for Sensor Logger watch HTTP Push")
    ap.add_argument("--listen", default="0.0.0.0", help="HTTP Push listen address")
    ap.add_argument("--port", type=int, default=8000, help="HTTP Push listen port")
    ap.add_argument("--calibration", help="path to the calibration JSON")
    ap.add_argument("--dead-zone", type=float, help="tilt dead zone in degrees (default: 4)")
    ap.add_argument("--watch-steering",
                    choices=("trackpad", "learned", "stroke", "hybrid", "continuous", "rotation", "tilt"),
                    help="watch cursor mapping (default: trackpad; saved calibration uses tilt)")
    ap.add_argument("--watch-gain", type=float, default=1.0,
                    help="sensitivity multiplier for watch steering (default: 1.0)")
    ap.add_argument("--watch-hold-assist", action="store_true",
                    help="enable optional held-angle travel assistance in hybrid steering")
    calibration_mode = ap.add_mutually_exclusive_group()
    calibration_mode.add_argument("--saved", action="store_true", help="reuse the last calibration")
    calibration_mode.add_argument("--calibrate", action="store_true", help="set custom directions with live data")
    ap.add_argument("--show", action="store_true", help="only print tilt angles")
    ap.add_argument("--dry", action="store_true", help="do not move the mouse")
    ap.add_argument("--no-click", action="store_true", help="cursor only, no click detection")
    ap.add_argument("--print-click", action="store_true", help="show detected clicks without clicking")
    args = ap.parse_args()
    if args.dead_zone is not None and not 0 <= args.dead_zone < 90:
        ap.error("--dead-zone must be between 0 and 90 degrees")
    if not math.isfinite(args.watch_gain) or args.watch_gain <= 0:
        ap.error("--watch-gain must be a positive number")
    if args.calibrate and args.replay:
        ap.error("--calibrate requires live sensor data")

    watch = args.sensor_logger or bool(args.replay and ws.is_watch_recording(args.replay))
    custom_tilt = args.calibrate or args.saved or args.calibration or args.dead_zone is not None
    if args.watch_steering and not watch:
        ap.error("--watch-steering requires watch input")
    if args.watch_steering and args.watch_steering != "tilt" and custom_tilt:
        ap.error("calibration and --dead-zone apply to watch tilt steering")
    watch_movement = watch and args.watch_steering != "tilt" and not custom_tilt
    steering = args.watch_steering or ("hybrid" if args.watch_hold_assist else "trackpad")
    if args.watch_hold_assist and (not watch_movement or steering != "hybrid"):
        ap.error("--watch-hold-assist requires hybrid watch steering")
    dead_zone = DEAD_ZONE_DEG if args.dead_zone is None else args.dead_zone
    calibration = args.calibration or (ws.CALIBRATION_FILE if watch else CAL_FILE)
    src = None
    try:
        if args.replay:
            src = ws.WatchReplaySource(args.replay) if watch else ReplaySource(args.replay)
        elif watch:
            src = ws.WatchLiveSource(args.listen, args.port)
        else:
            src = LiveSource(args.url)
        wait_for_data(src, watch, gyro_only=watch_movement and steering in ("trackpad", "learned") and not args.show)
        if args.show:
            show_angles(src)
        if watch_movement:
            cal = None
        elif watch and not (args.calibrate or args.saved or args.calibration):
            cal = ws.level_calibration()
            print("A level, face-up watch is neutral. Use --calibrate for a different wearing position.")
        elif args.saved or args.replay:
            if not os.path.exists(calibration):
                raise SystemExit(f"No saved calibration at {calibration}. Calibrate live first or use --show.")
            cal = load_calibration(calibration)
            if args.saved and watch and not args.replay and any(
                    cal[pose] <= dead_zone for pose in ("right", "left", "up", "down")):
                print("The saved watch calibration has an invalid direction. Starting guided calibration.")
                cal = calibrate(src, calibration, dead_zone, watch=True)
        else:
            cal = calibrate(src, calibration, dead_zone, watch=watch)
        clicker = None
        if not args.no_click:
            model = watch_click.model_path(watch_click.MODEL_FILE) if watch else cm.MODEL_FILE
            if os.path.exists(model):
                clicker = watch_click.WatchClicker(src) if watch else Clicker(src)
            else:
                trainer = "watch_click_model.py" if watch else "click_model.py"
                print(f"No click model yet (see {trainer}). Cursor only.")
        if watch_movement and steering in ("stroke", "continuous"):
            # Allow the first orientation packet to arrive after the gravity channel.
            deadline = time.monotonic() + 1.2
            while src.read_orientation() is None and time.monotonic() < deadline:
                time.sleep(0.025)
            if src.read_orientation() is None:
                steering = "hybrid" if steering == "stroke" else "rotation"
                print("Watch orientation unavailable. Using gyroscope-only steering.")
        if watch_movement:
            control_watch_movement(src, args.dry, clicker, args.print_click, args.watch_gain,
                                   steering, args.watch_hold_assist)
        else:
            control(src, cal, args.dry, clicker, args.print_click, watch=watch, dead_zone=dead_zone)
    except KeyboardInterrupt:
        print("\nStopped.")
    except (OSError, ValueError) as error:
        ap.error(str(error))
    finally:
        if isinstance(src, ws.WatchLiveSource):
            src.close()


if __name__ == "__main__":
    main()
