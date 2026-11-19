"""AirCursor Part 2 prototype: wrist tilt -> cursor velocity.

Input is phyphox remote access on a phone strapped to the wrist (stand-in until the watch works),
or a recorded phyphox Accelerometer.csv (replay, also usable as the demo backup).

Calibration is guided: hold still, then tilt right, left, up and down when asked. The program
learns from this which way each direction moves the gravity vector, so it works for any phone
placement without changing settings. The result is saved to calibration.json.

Usage:
  python air_cursor.py http://10.0.0.213              calibrate, then control the cursor
  python air_cursor.py http://10.0.0.213 --saved      reuse the last calibration
  python air_cursor.py http://10.0.0.213 --show       only print tilt angles
  python air_cursor.py --replay pilot/B_twist/Accelerometer.csv [--dry]   (uses the saved calibration)
Option --dry prints speeds without moving the mouse. Stop with Ctrl+C.
"""
import argparse
import csv
import json
import math
import os
import time

import requests

# ---------------- settings (tune these) ----------------
DEAD_ZONE_DEG = 5.0      # tilt smaller than this does not move the cursor
MAX_SPEED = 1200.0       # pixels per second at full tilt (speed cap)
GAMMA = 1.6              # >1: small tilts move slowly for precision, large tilts move fast
FULL_SPEED_AT = 0.8      # full speed at this fraction of the tilt shown during calibration
SMOOTH = 0.25            # 0..1, weight of the newest sample (lower = smoother but laggier)
POLL_HZ = 50
STALE_S = 0.5            # stop the cursor if no new sample arrives for this long
CAL_NEUTRAL_S = 3.0
CAL_HOLD_S = 2.5         # each direction: tilt and hold
CAL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibration.json")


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
    """Latest accelerometer sample from phyphox remote access."""

    def __init__(self, url):
        self.url = url.rstrip("/")
        if not self.url.startswith("http"):
            self.url = "http://" + self.url
        self.s = requests.Session()
        names = [b["name"] for b in self.s.get(self.url + "/config", timeout=5).json()["buffers"]]
        self.keys = [next(n for n in names if n.lower() == k) for k in ("accx", "accy", "accz", "acc_time")]
        self.s.get(self.url + "/control?cmd=start", timeout=5)   # same as pressing the play button
        self.last_t = None

    def read(self):
        """Returns (ax, ay, az, is_new) or None if there is no data yet."""
        d = self.s.get(self.url + "/get?" + "&".join(self.keys), timeout=2).json()["buffer"]
        vals = [d[k]["buffer"][-1] if d[k]["buffer"] else None for k in self.keys]
        if None in vals:
            return None
        is_new = vals[3] != self.last_t
        self.last_t = vals[3]
        return vals[0], vals[1], vals[2], is_new


class ReplaySource:
    """Plays a phyphox Accelerometer.csv back in real time."""

    def __init__(self, path):
        with open(path, newline="") as f:
            rows = list(csv.reader(f))[1:]
        self.data = [tuple(float(x) for x in r[:4]) for r in rows if r]
        self.t0 = time.time()

    def read(self):
        t = time.time() - self.t0 + self.data[0][0]
        if t > self.data[-1][0]:
            raise KeyboardInterrupt  # end of recording
        lo, hi = 0, len(self.data) - 1
        while lo < hi:                # last sample at or before t
            mid = (lo + hi + 1) // 2
            if self.data[mid][0] <= t:
                lo = mid
            else:
                hi = mid - 1
        _, ax, ay, az = self.data[lo]
        return ax, ay, az, True


def wait_for_data(src):
    while src.read() is None:
        print("Waiting for data... (press the play button in phyphox)", end="\r")
        time.sleep(0.3)


# ---------------- calibration ----------------
def collect(src, seconds, msg):
    """Gravity directions (unit vectors) over the last 60% of the window, after the user has settled."""
    print(msg)
    samples, start = [], time.time()
    end = start + seconds
    while time.time() < end:
        r = src.read()
        if r and time.time() > start + 0.4 * seconds:
            samples.append(unit(r[:3]))
        print(f"   {end - time.time():4.1f} s ", end="\r")
        time.sleep(1 / POLL_HZ)
    print()
    return mean_unit(samples)


def calibrate(src):
    input("\nCalibration. Strap the phone on as during use, then press Enter to start.")
    g0 = collect(src, CAL_NEUTRAL_S, "1/5  Hold your arm in a comfortable neutral pose and keep still.")
    gr = collect(src, CAL_HOLD_S, "2/5  Tilt RIGHT (twist the forearm) as far as is comfortable, and hold.")
    gl = collect(src, CAL_HOLD_S, "3/5  Tilt LEFT as far as is comfortable, and hold.")
    gu = collect(src, CAL_HOLD_S, "4/5  Point UP (tilt the whole forearm at the elbow), and hold.")
    gd = collect(src, CAL_HOLD_S, "5/5  Point DOWN, and hold.")

    ux = unit(sub(gr, gl))                        # screen right
    uy = unit(sub(gd, gu))                        # screen down
    uy = unit(sub(uy, [dot(uy, ux) * x for x in ux]))   # keep the two directions independent
    cal = {"g0": g0, "ux": ux, "uy": uy,
           "right": proj_deg(gr, g0, ux), "left": -proj_deg(gl, g0, ux),
           "down": proj_deg(gd, g0, uy), "up": -proj_deg(gu, g0, uy)}
    print("Tilt reached: right %.0f, left %.0f, up %.0f, down %.0f degrees"
          % (cal["right"], cal["left"], cal["up"], cal["down"]))
    weak = [k for k in ("right", "left", "up", "down") if cal[k] < DEAD_ZONE_DEG + 5]
    if weak:
        print("Warning: hardly any tilt for " + ", ".join(weak) + ". Run again and tilt further.")
    with open(CAL_FILE, "w") as f:
        json.dump(cal, f, indent=1)
    return cal


def load_calibration():
    with open(CAL_FILE) as f:
        cal = json.load(f)
    print("Using saved calibration: right %.0f, left %.0f, up %.0f, down %.0f degrees"
          % (cal["right"], cal["left"], cal["up"], cal["down"]))
    return cal


# ---------------- control ----------------
def axis_speed(dev, reach_pos, reach_neg):
    """Signed speed in px/s: dead zone, then a power curve up to the speed cap.
    Full speed at FULL_SPEED_AT of the tilt reached in that direction during calibration."""
    a = abs(dev)
    if a < DEAD_ZONE_DEG:
        return 0.0
    full = max(DEAD_ZONE_DEG + 5.0, FULL_SPEED_AT * (reach_pos if dev > 0 else reach_neg))
    r = min((a - DEAD_ZONE_DEG) / (full - DEAD_ZONE_DEG), 1.0)
    return math.copysign(r ** GAMMA * MAX_SPEED, dev)


def show_angles(src):
    while True:
        r = src.read()
        if r:
            p, ro = tilt_angles(*r[:3])
            print(f"pitch {p:+7.1f}   roll {ro:+7.1f}     ", end="\r")
        time.sleep(1 / POLL_HZ)


def control(src, cal, dry):
    mouse = None
    if not dry:
        from pynput.mouse import Controller
        mouse = Controller()
    g = None
    carry_x = carry_y = 0.0
    last_new = last_loop = time.time()
    print("Controlling the cursor. Return to neutral to stop it; Ctrl+C to quit.")
    while True:
        now = time.time()
        dt, last_loop = now - last_loop, now
        r = src.read()
        if r and r[3]:
            last_new = now
            new = unit(r[:3])
            g = new if g is None else unit([a + SMOOTH * (b - a) for a, b in zip(g, new)])
        dx_deg = dy_deg = vx = vy = 0.0
        if g is not None and now - last_new <= STALE_S:     # no fresh data: do not let the cursor drift
            dx_deg = proj_deg(g, cal["g0"], cal["ux"])
            dy_deg = proj_deg(g, cal["g0"], cal["uy"])
            vx = axis_speed(dx_deg, cal["right"], cal["left"])
            vy = axis_speed(dy_deg, cal["down"], cal["up"])
        carry_x += vx * dt
        carry_y += vy * dt
        mx, my = int(carry_x), int(carry_y)
        carry_x -= mx
        carry_y -= my
        if mouse and (mx or my):
            mouse.move(mx, my)
        print(f"tilt x {dx_deg:+6.1f}  y {dy_deg:+6.1f} deg | speed x {vx:+6.0f}  y {vy:+6.0f} px/s   ", end="\r")
        time.sleep(max(0.0, 1 / POLL_HZ - (time.time() - now)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url", nargs="?", default="http://10.0.0.213")
    ap.add_argument("--replay", help="phyphox Accelerometer.csv to play back instead of live data")
    ap.add_argument("--saved", action="store_true", help="reuse the last calibration")
    ap.add_argument("--show", action="store_true", help="only print tilt angles")
    ap.add_argument("--dry", action="store_true", help="do not move the mouse")
    args = ap.parse_args()

    src = ReplaySource(args.replay) if args.replay else LiveSource(args.url)
    try:
        wait_for_data(src)
        if args.show:
            show_angles(src)
        if args.saved or args.replay:
            if not os.path.exists(CAL_FILE):
                raise SystemExit("No saved calibration yet. Run once with live data first.")
            cal = load_calibration()
        else:
            cal = calibrate(src)
        control(src, cal, args.dry)
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
