"""AirCursor Part 2 prototype: wrist tilt -> cursor velocity.

Input is phyphox remote access on a phone strapped to the wrist (stand-in until the watch works),
or a recorded phyphox Accelerometer.csv (replay, also usable as the demo backup).

Usage:
  python air_cursor.py http://172.20.10.1             calibrate, then control the cursor
  python air_cursor.py http://172.20.10.1 --show      only print tilt angles (to check axes)
  python air_cursor.py --replay pilot/B_twist/Accelerometer.csv [--dry]
Options: --no-range skips the tilt-range calibration; --dry prints speeds without moving the mouse.
Stop with Ctrl+C.
"""
import argparse
import csv
import math
import time

import requests

# ---------------- settings (tune these) ----------------
DEAD_ZONE_DEG = 5.0      # tilt smaller than this does not move the cursor
DEFAULT_MAX_TILT = 30.0  # tilt that gives full speed, used when the range calibration is skipped
MAX_SPEED = 1200.0       # pixels per second at full tilt (speed cap)
GAMMA = 1.6              # >1: small tilts move slowly for precision, large tilts move fast
SMOOTH = 0.25            # 0..1, weight of the newest sample (lower = smoother but laggier)
X_AXIS, Y_AXIS = "roll", "pitch"   # which tilt angle drives which screen direction
INVERT_X, INVERT_Y = True, True    # flip a direction if the cursor goes the wrong way
                                   # (True, True: phone top toward the fingers, screen facing out)
POLL_HZ = 50
STALE_S = 0.5            # stop the cursor if no new sample arrives for this long
CAL_NEUTRAL_S = 3.0
CAL_RANGE_S = 5.0


def tilt_angles(ax, ay, az):
    """Pitch and roll in degrees from the gravity direction in the accelerometer signal."""
    pitch = math.degrees(math.atan2(-ax, math.hypot(ay, az)))
    roll = math.degrees(math.atan2(ay, az))
    return pitch, roll


def angle_diff(a, b):
    """a - b wrapped to [-180, 180), so roll does not jump at +-180 degrees."""
    return (a - b + 180.0) % 360.0 - 180.0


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


def collect_angles(src, seconds, msg):
    print(msg)
    samples, end = [], time.time() + seconds
    while time.time() < end:
        r = src.read()
        if r:
            samples.append(tilt_angles(*r[:3]))
        print(f"   {end - time.time():4.1f} s left ", end="\r")
        time.sleep(1 / POLL_HZ)
    print()
    return samples


def calibrate(src, do_range):
    s = collect_angles(src, CAL_NEUTRAL_S,
                       "Calibration 1/2: hold your wrist in a comfortable neutral pose and keep still.")
    ref_p, ref_r = s[0]
    neutral = {"pitch": ref_p + sum(angle_diff(p, ref_p) for p, _ in s) / len(s),
               "roll": ref_r + sum(angle_diff(r, ref_r) for _, r in s) / len(s)}
    # full-speed tilt for each direction separately (e.g. left and right reach usually differ)
    max_tilt = {(axis, sign): DEFAULT_MAX_TILT for axis in ("pitch", "roll") for sign in (1, -1)}
    if do_range:
        s = collect_angles(src, CAL_RANGE_S,
                           "Calibration 2/2: twist your forearm left and right, then point your hand up and down "
                           "by tilting the whole forearm at the elbow, as far as is comfortable.")
        for i, axis in enumerate(("pitch", "roll")):
            devs = [angle_diff(a[i], neutral[axis]) for a in s]
            for sign in (1, -1):
                reach = max([sign * d for d in devs] + [0.0])
                max_tilt[(axis, sign)] = max(DEAD_ZONE_DEG + 5.0, 0.8 * reach)   # 80% of the comfortable reach
    print("Neutral pitch %.1f, roll %.1f" % (neutral["pitch"], neutral["roll"]))
    print("Full speed at pitch +%.0f / -%.0f, roll +%.0f / -%.0f degrees"
          % (max_tilt[("pitch", 1)], max_tilt[("pitch", -1)], max_tilt[("roll", 1)], max_tilt[("roll", -1)]))
    return neutral, max_tilt


def axis_speed(dev, max_tilt, axis):
    """Signed speed in px/s: dead zone, then a power curve up to the speed cap."""
    a = abs(dev)
    if a < DEAD_ZONE_DEG:
        return 0.0
    full = max_tilt[(axis, 1 if dev > 0 else -1)]
    r = min((a - DEAD_ZONE_DEG) / max(full - DEAD_ZONE_DEG, 1e-6), 1.0)
    return math.copysign(r ** GAMMA * MAX_SPEED, dev)


def show_angles(src):
    while True:
        r = src.read()
        if r:
            p, ro = tilt_angles(*r[:3])
            print(f"pitch {p:+7.1f}   roll {ro:+7.1f}     ", end="\r")
        time.sleep(1 / POLL_HZ)


def control(src, neutral, max_tilt, dry):
    mouse = None
    if not dry:
        from pynput.mouse import Controller
        mouse = Controller()
    sm = None
    carry_x = carry_y = 0.0
    last_new = last_loop = time.time()
    print("Controlling the cursor. Return to neutral to stop it; Ctrl+C to quit.")
    while True:
        now = time.time()
        dt, last_loop = now - last_loop, now
        r = src.read()
        if r and r[3]:
            last_new = now
            ang = dict(zip(("pitch", "roll"), tilt_angles(*r[:3])))
            if sm is None:
                sm = ang
            else:
                sm = {k: sm[k] + SMOOTH * angle_diff(ang[k], sm[k]) for k in sm}
        dx_deg = dy_deg = 0.0
        if sm is None or now - last_new > STALE_S:
            vx = vy = 0.0            # no fresh data: do not let the cursor drift
        else:
            dx_deg = angle_diff(sm[X_AXIS], neutral[X_AXIS])
            dy_deg = angle_diff(sm[Y_AXIS], neutral[Y_AXIS])
            vx = axis_speed(dx_deg, max_tilt, X_AXIS)
            vy = axis_speed(dy_deg, max_tilt, Y_AXIS)
            vx, vy = (-vx if INVERT_X else vx), (-vy if INVERT_Y else vy)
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
    ap.add_argument("url", nargs="?", default="http://172.20.10.1")
    ap.add_argument("--replay", help="phyphox Accelerometer.csv to play back instead of live data")
    ap.add_argument("--show", action="store_true", help="only print tilt angles")
    ap.add_argument("--no-range", action="store_true", help="skip the tilt-range calibration")
    ap.add_argument("--dry", action="store_true", help="do not move the mouse")
    args = ap.parse_args()

    src = ReplaySource(args.replay) if args.replay else LiveSource(args.url)
    try:
        wait_for_data(src)
        if args.show:
            show_angles(src)
        neutral, max_tilt = calibrate(src, not args.no_range and not args.replay)
        control(src, neutral, max_tilt, args.dry)
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
