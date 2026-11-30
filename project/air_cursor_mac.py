"""AirCursor: continuous wrist-tilt cursor control and gesture clicking.

Input can be a Sensor Logger watch stream, a recorded watch folder, or phyphox.
The watch uses fist-and-release clicks; phyphox uses the original double wrist twist.

Calibration is guided: hold still, then tilt right, left, up and down when asked. The program
learns how each direction moves the gravity vector. Watch and phone calibrations are saved separately.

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


def wait_for_data(src, watch=False):
    hint = "start Sensor Logger Wrist Motion" if watch else "press the play button in phyphox"
    while src.read() is None:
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


def screen_width():
    """Width of the main screen in the units the mouse moves in (falls back to 1920).
    No tkinter: the Tk bundled with macOS's Python 3.9 aborts the whole program on newer macOS."""
    try:
        if os.name == "nt":
            import ctypes
            w = ctypes.windll.user32.GetSystemMetrics(0)          # SM_CXSCREEN
        elif sys.platform == "darwin":
            import Quartz                                         # installed together with pynput
            w = int(Quartz.CGDisplayBounds(Quartz.CGMainDisplayID()).size.width)   # points
        else:
            w = 1920
        return w if w > 0 else 1920
    except Exception:
        return 1920


SCREEN_W = screen_width()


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
    ap.add_argument("--dead-zone", type=float, default=DEAD_ZONE_DEG, help="neutral dead zone in degrees")
    calibration_mode = ap.add_mutually_exclusive_group()
    calibration_mode.add_argument("--saved", action="store_true", help="reuse the last calibration")
    calibration_mode.add_argument("--calibrate", action="store_true", help="set custom directions with live data")
    ap.add_argument("--show", action="store_true", help="only print tilt angles")
    ap.add_argument("--dry", action="store_true", help="do not move the mouse")
    ap.add_argument("--no-click", action="store_true", help="cursor only, no click detection")
    ap.add_argument("--print-click", action="store_true", help="show detected clicks without clicking")
    args = ap.parse_args()
    if not 0 <= args.dead_zone < 90:
        ap.error("--dead-zone must be between 0 and 90 degrees")
    if args.calibrate and args.replay:
        ap.error("--calibrate requires live sensor data")

    watch = args.sensor_logger or bool(args.replay and ws.is_watch_recording(args.replay))
    calibration = args.calibration or (ws.CALIBRATION_FILE if watch else CAL_FILE)
    src = None
    try:
        if args.replay:
            src = ws.WatchReplaySource(args.replay) if watch else ReplaySource(args.replay)
        elif watch:
            src = ws.WatchLiveSource(args.listen, args.port)
        else:
            src = LiveSource(args.url)
        wait_for_data(src, watch)
        if args.show:
            show_angles(src)
        if watch and not (args.calibrate or args.saved or args.calibration):
            cal = ws.level_calibration()
            print("A level, face-up watch is neutral. Use --calibrate for a different wearing position.")
        elif args.saved or args.replay:
            if not os.path.exists(calibration):
                raise SystemExit(f"No saved calibration at {calibration}. Calibrate live first or use --show.")
            cal = load_calibration(calibration)
            if args.saved and watch and not args.replay and any(
                    cal[pose] <= args.dead_zone for pose in ("right", "left", "up", "down")):
                print("The saved watch calibration has an invalid direction. Starting guided calibration.")
                cal = calibrate(src, calibration, args.dead_zone, watch=True)
        else:
            cal = calibrate(src, calibration, args.dead_zone, watch=watch)
        clicker = None
        if not args.no_click:
            model = watch_click.MODEL_FILE if watch else cm.MODEL_FILE
            if os.path.exists(model):
                clicker = watch_click.WatchClicker(src) if watch else Clicker(src)
            else:
                trainer = "watch_click_model.py" if watch else "click_model.py"
                print(f"No click model yet (see {trainer}). Cursor only.")
        control(src, cal, args.dry, clicker, args.print_click, watch=watch, dead_zone=args.dead_zone)
    except KeyboardInterrupt:
        print("\nStopped.")
    except (OSError, ValueError) as error:
        ap.error(str(error))
    finally:
        if isinstance(src, ws.WatchLiveSource):
            src.close()


if __name__ == "__main__":
    main()
