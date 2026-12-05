"""Learn which screen axis a wrist stroke is meant for, from the labelled watch steering recordings.

The rule-based trackpad sends wrist roll to the horizontal axis and wrist flexion to the vertical axis.
In the Up_ and Down_ recordings, people mostly rolled their wrist while flexing it a little, so the cursor
went sideways. This model learns from the folder labels (Left_and_right_ is horizontal; Up_, Down_ and
Up_and_down_ are vertical) instead:

- A logistic regression reads the shape of the stroke so far and predicts horizontal or vertical.
- Horizontal strokes follow the main rotation direction (first principal component) of the
  Left_and_right_ strokes.
- Vertical strokes move at the rotation speed along the stroke's own direction. The sign of the wrist
  flexion (pitch) picks up or down, as in every Up_ and Down_ recording.

The live trackpad sends each gyro sample only to the predicted axis.
"""

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np

from watch_source import read_watch_csv

HERE = Path(__file__).resolve().parent
MODEL_FILE = HERE / "watch_motion_model.json"
STROKE_RATE = 0.105          # rad/s; matches the trackpad stop rate
STROKE_END_S = 0.06          # a stroke ends after this long below STROKE_RATE
STROKE_MIN_ANGLE = math.radians(0.85)  # matches the trackpad start angle
MAX_GAP_S = 0.075
SWITCH_MARGIN = 0.15         # leave the chosen axis only when the other one is clearly more likely
PREFIX_STEP_S = 0.02
PREFIX_MAX_S = 0.6
HORIZONTAL_PREFIXES = ("left_and_right_",)
VERTICAL_PREFIXES = ("up_", "down_")  # "up_" also covers Up_and_down_
FEATURES = ("share_roll", "share_pitch", "share_yaw", "straight_roll", "straight_pitch", "straight_yaw",
            "log_angle_deg", "log_peak_rate")


def folder_axis(name):
    """0 = horizontal, 1 = vertical, None = not a steering recording."""
    lowered = name.lower()
    if lowered.startswith(HORIZONTAL_PREFIXES):
        return 0
    if lowered.startswith(VERTICAL_PREFIXES):
        return 1
    return None


def folder_round(name):
    match = re.search(r"_(\d+)(?:-|$)", name)
    return int(match[1]) if match else 0


class Stroke:
    """Accumulate one continuous wrist turn, using the same thresholds live and in training."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.active = False
        self.net = [0.0, 0.0, 0.0]
        self.total = [0.0, 0.0, 0.0]
        self.duration = self.quiet = self.peak = 0.0

    def update(self, elapsed, rates):
        """Add one sample. Return True while a stroke is in progress."""
        speed = math.hypot(*rates)
        if speed < STROKE_RATE:
            if self.active:
                self.quiet += elapsed
                if self.quiet >= STROKE_END_S:
                    self.reset()
            return self.active
        self.active = True
        self.quiet = 0.0
        for axis, rate in enumerate(rates):
            self.net[axis] += rate * elapsed
            self.total[axis] += abs(rate) * elapsed
        self.duration += elapsed
        self.peak = max(self.peak, speed)
        return True

    def angle(self):
        return sum(self.total)

    def features(self):
        total = max(self.angle(), 1e-9)
        return [*(part / total for part in self.total),
                *(net / max(part, 1e-9) for net, part in zip(self.net, self.total)),
                math.log1p(math.degrees(total)), math.log1p(self.peak)]


def recording_strokes(gyro):
    """Yield (prefix features, stroke id) for every PREFIX_STEP_S of each stroke, plus its final shape."""
    stroke, stroke_id, last_stamp, next_prefix = Stroke(), 0, None, PREFIX_STEP_S
    pending = None
    for stamp, *rates in gyro:
        elapsed = 0.0 if last_stamp is None else stamp - last_stamp
        last_stamp = stamp
        if not 0 < elapsed <= MAX_GAP_S:
            stroke.reset()
            continue
        was_active = stroke.active
        stroke.update(elapsed, rates)
        if was_active and not stroke.active:
            if pending is not None:
                yield pending, stroke_id
            stroke_id, next_prefix, pending = stroke_id + 1, PREFIX_STEP_S, None
            continue
        if not stroke.active or stroke.angle() < STROKE_MIN_ANGLE:
            continue
        pending = stroke.features()
        if stroke.duration >= next_prefix and stroke.duration <= PREFIX_MAX_S:
            yield pending, stroke_id
            next_prefix += PREFIX_STEP_S


def load_steering(data):
    """Return [(name, axis, round, gyro)] for the labelled steering recordings."""
    result = []
    for folder in sorted(Path(data).iterdir()):
        axis = folder_axis(folder.name)
        if axis is not None and folder.is_dir():
            result.append((folder.name, axis, folder_round(folder.name), read_watch_csv(folder, "gyroscope")))
    return result


def stroke_samples(recordings):
    """Rows of features with labels, round, a stroke key, and a weight that counts each stroke once."""
    X, y, rounds, keys = [], [], [], []
    for name, axis, rnd, gyro in recordings:
        for features, stroke_id in recording_strokes(gyro):
            X.append(features)
            y.append(axis)
            rounds.append(rnd)
            keys.append(f"{name}#{stroke_id}")
    keys = np.asarray(keys)
    _, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    return np.asarray(X), np.asarray(y), np.asarray(rounds), keys, 1.0 / counts[inverse]


def principal_direction(gyro_rows, sign_axis):
    """Main rotation direction of active samples, oriented so that sign_axis is positive."""
    rates = gyro_rows[np.linalg.norm(gyro_rows, axis=1) >= 2 * STROKE_RATE]
    _, _, vt = np.linalg.svd(rates, full_matrices=False)
    direction = vt[0]
    return direction if direction[sign_axis] > 0 else -direction


def fit(recordings):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X, y, _, _, weight = stroke_samples(recordings)
    if len(set(y)) < 2:
        raise ValueError("Training needs both Left_and_right_ and Up_/Down_ recordings.")
    classifier = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000))
    classifier.fit(X, y, logisticregression__sample_weight=weight)
    rows = np.concatenate([gyro[:, 1:] for _, axis, _, gyro in recordings if axis == 0])
    # Positive roll moves right, as in the rule-based trackpad.
    scaler, regression = classifier.steps[0][1], classifier.steps[-1][1]
    return {"features": list(FEATURES), "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
            "coef": regression.coef_[0].tolist(), "intercept": float(regression.intercept_[0]),
            "horizontal": principal_direction(rows, 0).tolist()}


def predict_vertical(bundle, X):
    """1 where the bundle predicts a vertical stroke."""
    z = (np.asarray(X) - bundle["mean"]) / bundle["scale"] @ bundle["coef"] + bundle["intercept"]
    return (z >= 0).astype(int)


class LearnedSteering:
    """Project gyro rates onto the screen axis the model predicts for the current stroke."""

    def __init__(self, bundle):
        self.mean, self.scale = bundle["mean"], bundle["scale"]
        self.coef, self.intercept = bundle["coef"], bundle["intercept"]
        self.horizontal = [float(v) for v in bundle["horizontal"]]
        self.stroke = Stroke()
        self.choice = None

    def reset(self):
        self.stroke.reset()
        self.choice = None

    def vertical_probability(self, features):
        z = self.intercept + sum(c * (f - m) / s for c, f, m, s in zip(self.coef, features, self.mean, self.scale))
        return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, z))))

    def project(self, elapsed, roll, pitch, yaw):
        rates = (roll, pitch, yaw)
        horizontal = sum(u * r for u, r in zip(self.horizontal, rates))
        if not self.stroke.update(elapsed, rates):
            self.choice = None
            return horizontal, pitch
        if self.stroke.angle() >= STROKE_MIN_ANGLE:
            p = self.vertical_probability(self.stroke.features())
            if self.choice is None:
                self.choice = int(p >= 0.5)
            elif self.choice == 0 and p >= 0.5 + SWITCH_MARGIN:
                self.choice = 1
            elif self.choice == 1 and p <= 0.5 - SWITCH_MARGIN:
                self.choice = 0
        if self.choice is None:
            return horizontal, pitch
        if not self.choice:
            return horizontal, 0.0
        # Speed along the stroke's own direction; turning back gives a negative value.
        net = self.stroke.net
        length = math.hypot(*net)
        if length < 1e-9:
            return 0.0, pitch
        along = sum(n * r for n, r in zip(net, rates)) / length
        return 0.0, math.copysign(along, net[1])


def load(path=None):
    """Prefer a locally trained model over the one shipped in models/."""
    path = path or (MODEL_FILE if MODEL_FILE.is_file() else HERE / "models" / MODEL_FILE.name)
    return LearnedSteering(json.loads(Path(path).read_text()))


# ---------------- evaluation ----------------
def replay_travel(folder, steering=None, batch_s=0.1):
    """Replay a recording through the live trackpad in Sensor Logger sized batches.

    Return cursor travel in px as (left, right, up, down)."""
    import air_cursor_mac as ac

    gyro, acceleration = read_watch_csv(folder, "gyroscope"), read_watch_csv(folder, "acceleration")
    trackpad = ac.WatchTrackpad(1512, 982, 1.0, steering)
    travel = np.zeros(4)
    gi = ai = 0
    t = gyro[0, 0]
    while t < gyro[-1, 0]:
        t += batch_s
        gj, aj = np.searchsorted(gyro[:, 0], t, "right"), np.searchsorted(acceleration[:, 0], t, "right")
        trackpad.acceleration.extend((s, math.hypot(x, y, z)) for s, x, y, z in acceleration[ai:aj])
        for elapsed, vx, vy in trackpad.motion(gyro[gi:gj]):
            dx, dy = vx * elapsed, vy * elapsed
            travel += [max(-dx, 0), max(dx, 0), max(-dy, 0), max(dy, 0)]
        gi, ai = gj, aj
    return travel


def evaluate(data, recordings):
    from sklearn.metrics import balanced_accuracy_score

    X, y, rounds, keys, weight = stroke_samples(recordings)
    print(f"{len(recordings)} steering recordings, {len(set(keys))} strokes "
          f"({len(set(keys[y == 0]))} horizontal, {len(set(keys[y == 1]))} vertical), {len(y)} stroke prefixes.")
    print("\nLeave-one-round-out stroke accuracy (balanced, each stroke counted once):")
    held_models = {}
    by_round = {}
    for rnd in sorted(set(rounds)):
        train = [r for r in recordings if r[2] != rnd]
        bundle = fit(train)
        held_models[rnd] = bundle
        test = rounds == rnd
        prediction = predict_vertical(bundle, X[test])
        last = np.r_[keys[test][1:] != keys[test][:-1], True]
        early = X[test][:, 6] <= math.log1p(math.degrees(math.radians(5)))
        by_round[rnd] = (balanced_accuracy_score(y[test], prediction, sample_weight=weight[test]),
                         balanced_accuracy_score(y[test][last], prediction[last]),
                         balanced_accuracy_score(y[test][early], prediction[early]) if len(set(y[test][early])) > 1 else math.nan)
        print(f"  round {rnd}: all prefixes {by_round[rnd][0]:.2f}, first 5 degrees {by_round[rnd][2]:.2f}, "
              f"whole stroke {by_round[rnd][1]:.2f}")
    mean = np.nanmean(list(by_round.values()), axis=0)
    print(f"  mean:    all prefixes {mean[0]:.2f}, first 5 degrees {mean[2]:.2f}, whole stroke {mean[1]:.2f}")

    print("\nHeld-out replay through the live trackpad (100 ms batches), each round with a model trained on the "
          "other rounds.\n  On-axis = share of cursor travel along the recording's intended axis.")
    print(f"  {'recording':34s} {'on-axis rule':>12s} {'learned':>8s} {'on-axis px rule':>16s} {'learned':>8s}")
    totals = {}
    on_axis = lambda travel, axis: travel[2 * axis:2 * axis + 2].sum()
    for name, axis, rnd, _ in recordings:
        folder = Path(data) / name
        rule = replay_travel(folder)
        learned = replay_travel(folder, LearnedSteering(held_models[rnd]))
        kind = "horizontal" if axis == 0 else "vertical"
        for label, travel in (("rule", rule), ("learned", learned)):
            totals[(kind, label)] = totals.get((kind, label), 0) + travel
        share = lambda travel: on_axis(travel, axis) / max(travel.sum(), 1e-9)
        print(f"  {name[:34]:34s} {share(rule):12.0%} {share(learned):8.0%} "
              f"{on_axis(rule, axis):16.0f} {on_axis(learned, axis):8.0f}")
    for kind, axis in (("horizontal", 0), ("vertical", 1)):
        rule, learned = totals[(kind, "rule")], totals[(kind, "learned")]
        print(f"  {kind + ' total':34s} {on_axis(rule, axis) / rule.sum():12.0%} "
              f"{on_axis(learned, axis) / learned.sum():8.0%} {on_axis(rule, axis):16.0f} {on_axis(learned, axis):8.0f}")

    clicks = [folder for folder in sorted(Path(data).iterdir()) if folder.name.lower().startswith("click_")]
    if clicks:
        bundle = fit(recordings)
        rule = sum(replay_travel(folder).sum() for folder in clicks)
        learned = sum(replay_travel(folder, LearnedSteering(bundle)).sum() for folder in clicks)
        print(f"\nCursor drift while clicking (Click_ recordings, should stay small): rule {rule:.0f} px, "
              f"learned {learned:.0f} px.")

    matched, total = outward_flexion_signs(data)
    if total:
        print(f"Wrist flexion sign matched the intended direction in {matched} of {total} outward strokes "
              f"(Up_ and Down_ recordings).")


# ---------------- check: does the sign of wrist flexion give up or down? ----------------
HOLD_RATE = 0.25      # rad/s; slower than this counts as holding a pose
HOLD_MIN_S = 0.35
TURN_RATE = 0.3       # rad/s; faster than this is part of a turn
TURN_GAP_S = 0.15
TURN_MIN_S = 0.08
OUTWARD_MARGIN = 0.05  # change in unit gravity distance from the first held pose


def held_poses(gyro, gravity):
    """Still stretches as (start, end, mean unit gravity)."""
    t, quiet = gyro[:, 0], np.linalg.norm(gyro[:, 1:], axis=1) < HOLD_RATE
    poses, start = [], None
    for index, still in enumerate(np.r_[quiet, False]):
        if still and start is None:
            start = index
        elif not still and start is not None:
            inside = (gravity[:, 0] >= t[start]) & (gravity[:, 0] <= t[index - 1])
            if t[index - 1] - t[start] >= HOLD_MIN_S and inside.any():
                mean = gravity[inside, 1:].mean(axis=0)
                poses.append((t[start], t[index - 1], mean / np.linalg.norm(mean)))
            start = None
    return poses


def turns(gyro):
    """Index ranges of fast rotation, joining gaps shorter than TURN_GAP_S."""
    t = gyro[:, 0]
    active = np.flatnonzero(np.linalg.norm(gyro[:, 1:], axis=1) > TURN_RATE)
    spans = []
    for index in active:
        if spans and t[index] - t[spans[-1][1]] <= TURN_GAP_S:
            spans[-1][1] = index
        else:
            spans.append([index, index])
    return [(first, last + 1) for first, last in spans if t[last] - t[first] >= TURN_MIN_S]


def outward_flexion_signs(data):
    """Count outward turns in Up_/Down_ recordings whose net wrist flexion has the intended sign.

    A turn is outward when the pose held after it is further from the recording's first held pose than the
    pose held before it. Positive pitch should mean down, as in the trackpad.
    """
    matched = total = 0
    for folder in sorted(Path(data).iterdir()):
        intended = re.match(r"(up|down)_\d", folder.name.lower())
        if not intended or not folder.is_dir():
            continue
        gyro, gravity = read_watch_csv(folder, "gyroscope"), read_watch_csv(folder, "gravity")
        poses = held_poses(gyro, gravity)
        if not poses:
            continue
        neutral = poses[0][2]
        for first, end in turns(gyro):
            start, stop = gyro[first, 0], gyro[end - 1, 0]
            before = [pose for pose in poses if pose[1] <= start + 0.05]
            after = [pose for pose in poses if pose[0] >= stop - 0.05]
            if not before or not after:
                continue
            if np.linalg.norm(after[0][2] - neutral) <= np.linalg.norm(before[-1][2] - neutral) + OUTWARD_MARGIN:
                continue
            elapsed = np.clip(np.diff(gyro[first:end + 1, 0]), 0, MAX_GAP_S)[:end - first]
            pitch = np.sum(gyro[first:end, 2][:len(elapsed)] * elapsed)
            total += 1
            matched += (pitch > 0) == (intended[1] == "down")
    return matched, total


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=HERE / "watch_data")
    parser.add_argument("--no-eval", action="store_true", help="train and save without the held-out evaluation")
    args = parser.parse_args()
    recordings = load_steering(args.data)
    if not args.no_eval:
        evaluate(args.data, recordings)
    bundle = fit(recordings)
    MODEL_FILE.write_text(json.dumps(bundle, indent=1) + "\n")
    print(f"\nSaved {MODEL_FILE.name}. Horizontal axis (roll, pitch, yaw) = {np.round(bundle['horizontal'], 2)}.")


if __name__ == "__main__":
    main()
