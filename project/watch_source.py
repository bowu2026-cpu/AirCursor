"""Sensor Logger watch inputs for the existing AirCursor controller."""

import csv
import json
import math
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from statistics import median
from typing import NamedTuple

import numpy as np


WATCH_FILES = {
    "gravity": "WatchGravity.csv",
    "acceleration": "WatchAccelerometer.csv",
    "gyroscope": "WatchGyroscope.csv",
}
ORIENTATION_FILE = "WatchOrientation.csv"
ORIENTATION_TIMEOUT_S = 0.30
DATA_TIMEOUT_S = 0.5
MAX_BATCH_INTERVAL_S = 1.25
BATCH_GRACE_S = 0.30
STEERING_INTERVAL_S = 0.30
ROTATION_HISTORY_S = 0.25
CALIBRATION_FILE = Path(__file__).with_name("watch_calibration.json")


class WatchTiming(NamedTuple):
    stale_s: float
    cursor_speed_scale: float


DEFAULT_TIMING = WatchTiming(DATA_TIMEOUT_S, 1.0)


def level_calibration():
    """Use a level, face-up watch with the wearing orientation used in the recordings."""
    # A roll to the right increases watch Y. Tilting up increases watch X.
    return {
        "g0": [0., 0., 1.],
        "ux": [0., 1., 0.],
        "uy": [-1., 0., 0.],
        "right": 30., "left": 30., "up": 30., "down": 30.,
    }


def recording_folder(path):
    path = Path(path)
    return path.parent if path.suffix.lower() == ".csv" else path


def is_watch_recording(path):
    folder = recording_folder(path)
    return any((folder / name).is_file() for name in WATCH_FILES.values())


def read_watch_csv(folder, sensor):
    """Return sorted, unique rows in (elapsed seconds, x, y, z) order."""
    orientation = sensor == "orientation"
    path = Path(folder) / (ORIENTATION_FILE if orientation else WATCH_FILES[sensor])
    components = ("qw", "qx", "qy", "qz") if orientation else ("x", "y", "z")
    fields = ("seconds_elapsed", *components)
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not set(fields).issubset(reader.fieldnames or ()):
            raise ValueError(f"Missing time or sensor columns in {path}")
        try:
            values = np.asarray([[float(row[key]) for key in fields] for row in reader]).reshape(-1, len(fields))
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid watch sample in {path}") from error
    valid = np.isfinite(values).all(axis=1) & (values[:, 0] >= 0)
    if sensor in ("gravity", "orientation"):
        valid &= np.linalg.norm(values[:, 1:], axis=1) > 0
    values = values[valid]
    _, indices = np.unique(values[:, 0], return_index=True)
    if len(indices) < 2:
        raise ValueError(f"Too few usable samples in {path}")
    return values[indices]


def _history_arrays(a, g):
    return a[:, 0], a[:, 1:], g[:, 0], g[:, 1:]


class WatchReplaySource:
    """Replay the watch's gravity for steering and IMU for clicking."""

    def __init__(self, path):
        folder = recording_folder(path)
        self.gravity = read_watch_csv(folder, "gravity")
        self.a = read_watch_csv(folder, "acceleration")
        self.g = read_watch_csv(folder, "gyroscope")
        try:
            self.orientation = read_watch_csv(folder, "orientation")
        except FileNotFoundError:
            self.orientation = np.empty((0, 5))
        self.end = max(samples[-1, 0] for samples in (self.gravity, self.a, self.g))
        self.history_s = 4.0
        self.started = time.monotonic()
        self.last_index = -1
        self.rotation_index = 0
        self.acceleration_index = 0
        self.orientation_index = 0

    def _now(self):
        elapsed = time.monotonic() - self.started
        if elapsed > self.end:
            raise KeyboardInterrupt
        return elapsed

    def read(self):
        now = self._now()
        index = np.searchsorted(self.gravity[:, 0], now, side="right") - 1
        if index < 0 or now - self.gravity[index, 0] > DATA_TIMEOUT_S:
            return None
        fresh = index != self.last_index
        self.last_index = index
        return (*self.gravity[index, 1:], fresh)

    def watch_history(self):
        now = self._now()
        result = []
        for samples in (self.a, self.g, self.gravity):
            recent = samples[np.searchsorted(samples[:, 0], now - self.history_s):
                             np.searchsorted(samples[:, 0], now, side="right")]
            if len(recent) and now - recent[-1, 0] > DATA_TIMEOUT_S:
                recent = recent[:0]
            result.append(recent)
        return result

    def read_rotation(self):
        """Deliver each recorded gyro sample once, at its recorded time."""
        end = np.searchsorted(self.g[:, 0], self._now(), side="right")
        samples = self.g[self.rotation_index:end]
        self.rotation_index = end
        return samples

    def read_steering_acceleration(self):
        end = np.searchsorted(self.a[:, 0], self._now(), side="right")
        samples = self.a[self.acceleration_index:end]
        self.acceleration_index = end
        return samples

    def read_orientation(self):
        now = self._now()
        index = np.searchsorted(self.orientation[:, 0], now, side="right") - 1
        if index >= 0 and now - self.orientation[index, 0] <= ORIENTATION_TIMEOUT_S:
            return self.orientation[index]
        return None

    def read_orientation_samples(self):
        end = np.searchsorted(self.orientation[:, 0], self._now(), side="right")
        samples = self.orientation[self.orientation_index:end]
        self.orientation_index = end
        return samples

    def recent(self):
        return _history_arrays(*self.watch_history()[:2])


class WatchLiveSource:
    """Receive the Wear OS wrist-motion channels from Sensor Logger HTTP Push."""

    def __init__(self, host, port):
        self.lock = threading.Lock()
        self.buffers = {key: deque() for key in (*WATCH_FILES, "orientation")}
        self.received = {}
        self.new_gravity = False
        self.last_steering_times = {}
        self.session = None
        self.origin = None
        self.history_s = 4.0
        self.timing = DEFAULT_TIMING
        self.batch_intervals = deque(maxlen=5)

        class Handler(BaseHTTPRequestHandler):
            def do_POST(handler):
                if handler.path != "/data":
                    handler.send_error(404)
                    return
                try:
                    size = int(handler.headers.get("Content-Length", "0"))
                    if not 0 < size <= 4 * 1024 * 1024:
                        raise ValueError("Invalid payload size")
                    self.ingest(json.loads(handler.rfile.read(size)))
                except (TypeError, ValueError, UnicodeError):
                    handler.send_error(400, "Expected Sensor Logger JSON")
                    return
                handler.send_response(200)
                handler.send_header("Content-Length", "0")
                handler.end_headers()

            def log_message(self, *_args):
                pass

        self.server = ThreadingHTTPServer((host, port), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        print(f"Sensor Logger HTTP Push is listening on port {self.server.server_port}, path /data.")

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def ingest(self, message):
        if not isinstance(message, dict) or not isinstance(message.get("payload"), list):
            raise ValueError("Missing Sensor Logger payload")
        names = {"watchgravity": "gravity", "watchaccelerometer": "acceleration", "watchgyroscope": "gyroscope"}
        batch = {key: [] for key in self.buffers}
        for item in message["payload"]:
            try:
                name = "".join(c for c in item["name"].lower() if c.isalnum())
                stamp = int(item["time"])
                values = item["values"]
                if not isinstance(values, dict) or not 0 < stamp < 10**20:
                    continue
                if name == "watchorientation":
                    quaternion = tuple(float(values[key]) for key in ("qw", "qx", "qy", "qz"))
                    norm = math.hypot(*quaternion)
                    if math.isfinite(norm) and norm > 0:
                        batch["orientation"].append((stamp, *(value / norm for value in quaternion)))
                    continue
                channels = {names[name]: ""} if name in names else {}
                if name == "wristmotion":
                    channels = {"gravity": "gravity", "acceleration": "acceleration", "gyroscope": "rotationRate"}
            except (AttributeError, KeyError, OverflowError, TypeError, ValueError):
                continue
            for sensor, prefix in channels.items():
                try:
                    xyz = tuple(float(values[prefix + axis.upper() if prefix else axis]) for axis in "xyz")
                except (KeyError, TypeError, ValueError):
                    continue
                if all(map(math.isfinite, xyz)) and (sensor != "gravity" or any(xyz)):
                    batch[sensor].append((stamp, *xyz))

        latest = max((row[0] for rows in batch.values() for row in rows), default=None)
        if latest is None:
            return
        received = time.monotonic()
        with self.lock:
            if self.origin is None or message.get("sessionId") != self.session:
                last = max((buf[-1][0] for buf in self.buffers.values() if buf), default=0)
                if self.origin is not None and (latest - self.origin) / 1e9 <= last:
                    return  # a delayed packet from an older recording
                self.session = message.get("sessionId")
                self.origin = min(row[0] for rows in batch.values() for row in rows)
                self.received.clear()
                self.batch_intervals.clear()
                self.timing = DEFAULT_TIMING
                self.new_gravity = False
                self.last_steering_times.clear()
                for buf in self.buffers.values():
                    buf.clear()
            gravity = self.buffers["gravity"]
            previous_capture = gravity[-1][0] if gravity else None
            previous_receipt = self.received.get("gravity")
            for sensor, rows in batch.items():
                buf = self.buffers[sensor]
                for stamp, *xyz in sorted(rows, key=lambda row: row[0]):
                    t = (stamp - self.origin) / 1e9
                    if not buf or t > buf[-1][0]:
                        buf.append((t, *xyz))
                        self.received[sensor] = received
                        self.new_gravity |= sensor == "gravity"
                while buf and buf[0][0] < (latest - self.origin) / 1e9 - self.history_s:
                    buf.popleft()
            if (previous_capture is not None and previous_receipt is not None
                    and gravity and self.received.get("gravity") == received):
                capture_interval = gravity[-1][0] - previous_capture
                arrival_interval = received - previous_receipt
                # A delayed batch or an interrupted connection should not extend the timeout.
                if (0 < capture_interval <= MAX_BATCH_INTERVAL_S
                        and abs(arrival_interval - capture_interval) <= BATCH_GRACE_S):
                    self.batch_intervals.append(capture_interval)
                    interval = median(self.batch_intervals)
                    stale_s = max(DATA_TIMEOUT_S, interval + BATCH_GRACE_S)
                    # Travel less between steering updates when the app pushes large batches.
                    speed_scale = min(1.0, STEERING_INTERVAL_S / interval, DATA_TIMEOUT_S / stale_s)
                    self.timing = WatchTiming(stale_s, speed_scale)

    def read(self):
        with self.lock:
            gravity = self.buffers["gravity"]
            if not gravity or time.monotonic() - self.received["gravity"] > self.timing.stale_s:
                return None
            fresh, self.new_gravity = self.new_gravity, False
            return (*gravity[-1][1:], fresh)

    def watch_history(self):
        with self.lock:
            now = time.monotonic()
            return [np.asarray(self.buffers[sensor]).reshape(-1, 4)
                    if now - self.received.get(sensor, -math.inf) <= self.timing.stale_s else np.empty((0, 4))
                    for sensor in ("acceleration", "gyroscope", "gravity")]

    def read_rotation(self):
        return self._read_steering_samples("gyroscope", DATA_TIMEOUT_S)

    def read_steering_acceleration(self):
        return self._read_steering_samples("acceleration", DATA_TIMEOUT_S)

    def read_orientation_samples(self):
        return self._read_steering_samples("orientation", ORIENTATION_TIMEOUT_S)

    def _read_steering_samples(self, sensor, timeout):
        """Read new samples once and skip backlog after a dropped connection."""
        with self.lock:
            readings = self.buffers[sensor]
            if not readings or time.monotonic() - self.received[sensor] > timeout:
                self.last_steering_times.pop(sensor, None)
                return ()
            latest = readings[-1][0]
            last = self.last_steering_times.get(sensor)
            if last is None:
                samples = [readings[-1]]
            else:
                cutoff = max(last, latest - ROTATION_HISTORY_S)
                samples = []
                for sample in reversed(readings):
                    if sample[0] <= cutoff:
                        break
                    samples.append(sample)
                samples.reverse()
            self.last_steering_times[sensor] = latest
            origin_s = self.origin / 1e9
            # Use a common time base so a new recording cannot continue the old one.
            return [(origin_s + stamp, *components) for stamp, *components in samples]

    def read_orientation(self):
        with self.lock:
            orientations = self.buffers["orientation"]
            if orientations and time.monotonic() - self.received["orientation"] <= ORIENTATION_TIMEOUT_S:
                stamp, *quat = orientations[-1]
                return (self.origin / 1e9 + stamp, *quat)
            return None

    def recent(self):
        return _history_arrays(*self.watch_history()[:2])
