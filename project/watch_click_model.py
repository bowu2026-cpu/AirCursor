"""Train and run the Wear OS fist-and-release click model."""

import argparse
import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import click_model as cm
import watch_auto_labels as auto
import watch_release_model as release
from watch_source import DATA_TIMEOUT_S, DEFAULT_TIMING, read_watch_csv


HERE = Path(__file__).resolve().parent
MODEL_FILE = HERE / "watch_click_model.joblib"
MAX_SAMPLE_GAP_S = 0.25
RELEASE_MARGIN_S = 0.3
BACKGROUND_PREFIXES = ("up_", "down_", "left_and_right_", "nonclick_")
PAIR_THRESHOLD = .95
WATCH_CLICK_COOLDOWN_S = 1.0
PAIR_TRAIN_RELEASE_S = .40
PAIR_REPLAY_PHASES = (0, cm.STEP_S / 3, 2 * cm.STEP_S / 3)


def model_path(local_path):
    """Prefer a locally trained model over the version shipped with the project."""
    if local_path.is_file():
        return local_path
    return HERE / "models" / local_path.name


def window_features(ta, a, tg, g, end, duration):
    start = end - duration
    for times in (ta, tg):
        if len(times) < 2 or start < times[0] or end > times[-1]:
            return None
        first = np.searchsorted(times, start, side="right") - 1
        last = np.searchsorted(times, end, side="left")
        if np.any(np.diff(times[first:last + 1]) > MAX_SAMPLE_GAP_S):
            return None
    _, acc, gyro = cm.resample(ta, a, tg, g, start, end)
    base = cm.features(acc, gyro, gravity_offset=0.0)
    magnitude = np.linalg.norm(acc, axis=1)
    phases = [stat for part in np.array_split(magnitude, 3) for stat in (part.mean(), part.max())]
    return np.r_[base, phases]


def read_labels(path, folders):
    labels, groups = {}, {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not {"recording", "start_s", "end_s"}.issubset(reader.fieldnames or ()):
            raise ValueError("Labels need recording,start_s,end_s columns; group is optional.")
        for row in reader:
            folder = (row.get("recording") or "").strip()
            if folder not in folders:
                raise ValueError(f"Unknown watch recording in labels: {folder!r}")
            group = (row.get("group") or "").strip()
            if group and groups.setdefault(folder, group) != group:
                raise ValueError(f"Conflicting groups for {folder}")
            start, end = ((row.get(key) or "").strip() for key in ("start_s", "end_s"))
            if not start and not end:
                continue  # a group assignment for a recording without click labels
            try:
                start, end = float(start), float(end)
            except ValueError as error:
                raise ValueError(f"Invalid start/end on label line {reader.line_num}") from error
            if not math.isfinite(start) or not math.isfinite(end) or not 0 <= start < end:
                raise ValueError(f"Invalid click interval on label line {reader.line_num}")
            labels.setdefault(folder, []).append((start, end))
    for folder, spans in labels.items():
        spans.sort()
        if any(end > next_start for (_, end), (next_start, _) in zip(spans, spans[1:])):
            raise ValueError(f"Overlapping click intervals in {folder}")
    if not labels:
        raise ValueError("No click intervals found. Label the start of each fist and the end of the release.")
    return labels, groups


def default_group(name):
    match = re.search(r"_(\d+)(?:-|$)", name)
    return match[1] if match else name


def build_windows(folder, spans, duration):
    a, g = (read_watch_csv(folder, key) for key in ("acceleration", "gyroscope"))
    first, last = max(a[0, 0], g[0, 0]), min(a[-1, 0], g[-1, 0])
    if any(start < first - 0.05 or end > last + 0.05 for start, end in spans):
        raise ValueError(f"A click interval in {folder.name} is outside the overlapping watch signals.")
    times, features, targets = [], [], []
    represented = set()
    for end in np.arange(first + duration, last, cm.STEP_S):
        f = window_features(a[:, 0], a[:, 1:], g[:, 0], g[:, 1:], end, duration)
        if f is None:
            continue
        matches = [i for i, (s, e) in enumerate(spans)
                   if end - duration <= s and e <= end <= e + RELEASE_MARGIN_S]
        represented.update(matches)
        times.append(end)
        features.append(f)
        # Unmarked intervals in a click capture may contain other real clicks.
        before_release = any(s <= end < e - cm.STEP_S for s, e in spans)
        targets.append(1 if matches else (0 if before_release or not spans else -1))
    if len(represented) != len(spans):
        unable = [span for i, span in enumerate(spans) if i not in represented]
        raise ValueError(f"No complete click window in {folder.name} for {unable}; check timing and data gaps.")
    return np.array(times), np.array(features), np.array(targets, dtype=int)


def fit(recordings):
    if not recordings:
        raise ValueError("No usable watch windows were found.")
    X = np.concatenate([features[targets >= 0] for _, _, features, targets, _ in recordings])
    y = np.concatenate([targets[targets >= 0] for _, _, _, targets, _ in recordings])
    if not len(y) or not np.any(y == 1) or not np.any(y == 0):
        raise ValueError("Training needs annotated fist releases and non-click watch recordings.")
    return cm.make_model().fit(X, y)


def evaluate(recordings):
    groups = {group for group, *_ in recordings}
    positive_groups = {group for group, _, _, _, spans in recordings if spans}
    if len(positive_groups) < 2:
        print("Group-held-out evaluation needs fist labels in at least two recording groups.")
        return
    true_clicks = detected = false_clicks = negatives = 0
    for group in sorted(groups):
        train = [record for record in recordings if record[0] != group]
        if not any(len(y) and (y == 0).any() for _, _, _, y, _ in train):
            print(f"Skipping group {group}: no non-click windows in the other groups.")
            continue
        model = fit(train)
        for test_group, times, features, _, spans in recordings:
            if test_group != group or not len(times):
                continue
            detector = cm.Detector()
            fired_times = []
            last = times[0]
            for t, probability in zip(times, model.predict_proba(features)[:, 1]):
                if t - last > cm.STEP_S * 1.5:
                    detector.run = 0
                if detector.step(t, probability):
                    fired_times.append(t)
                last = t
            if spans:
                true_clicks += len(spans)
                detected += sum(any(end - cm.STEP_S <= t <= end + 0.6 for t in fired_times) for _, end in spans)
            else:
                negatives += len(times)
                false_clicks += len(fired_times)
    minutes = negatives * cm.STEP_S / 60
    print(f"Held-out groups: detected {detected}/{true_clicks} labelled fist releases; "
          f"{false_clicks} false clicks in {minutes:.1f} minutes of usable non-click windows.")


class PairTrigger:
    """Confirm the same high-scoring release twice before emitting one click."""

    def __init__(self, threshold):
        self.threshold = threshold
        self.last_click = self.last_candidate = self.last_seen = -math.inf
        self.run = 0

    def step(self, time_s, release, probability):
        if probability < self.threshold or release - self.last_click < WATCH_CLICK_COOLDOWN_S:
            self.run = 0
            return False
        consecutive = time_s - self.last_seen <= .16 and abs(release - self.last_candidate) <= .08
        self.run = self.run + 1 if consecutive else 1
        self.last_candidate, self.last_seen = release, time_s
        if self.run < 2:
            return False
        self.last_click = release
        self.run = 0
        return True


@dataclass
class PairRecording:
    group: str
    click: bool
    spans: list
    replays: list
    examples: list


def fit_pairs(recordings):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    features, labels, weights = [], [], []
    for rec in recordings:
        for features_for_release in rec.examples:
            features.extend(features_for_release)
            labels.extend([int(rec.click)] * len(features_for_release))
            weights.extend([1 / len(features_for_release)] * len(features_for_release))
    if len(set(labels)) != 2:
        raise ValueError("Pair training needs close/release candidates and steering candidates.")
    model = make_pipeline(StandardScaler(), LogisticRegression(C=2, class_weight="balanced"))
    return model.fit(features, labels, logisticregression__sample_weight=weights)


def pair_history(signals, t):
    history = [signal[np.searchsorted(signal[:, 0], t - auto.HISTORY_S):
                      np.searchsorted(signal[:, 0], t, side="right")]
               for signal in signals]
    if any(len(signal) < 2 or t - signal[-1, 0] > DATA_TIMEOUT_S for signal in history):
        return None
    return history


def replay_pairs(signals, phase, strong_level):
    """Recreate what a live detector can see without access to future samples."""
    first = max(signal[0, 0] for signal in signals)
    stop = min(signal[-1, 0] for signal in signals)
    observed, fresh_frames = [], 0
    for t in np.arange(first + cm.STEP_S + phase, stop, cm.STEP_S):
        history = pair_history(signals, t)
        if history is None:
            continue
        fresh_frames += 1
        pair = auto.latest_pair(history, MAX_SAMPLE_GAP_S, t, strong_level=strong_level, with_context=True)
        if pair is not None:
            observed.append((t, pair))
    return observed, fresh_frames * cm.STEP_S


def pair_examples(signals, click, spans, replays):
    """Group repeated replay observations of a release so they share one training weight."""
    by_release = {}
    frames = sorted((frame for sequence, _ in replays for frame in sequence), key=lambda frame: frame[1].end)
    anchor = -math.inf
    for time_s, pair in frames:
        # Fit the early views of a release and leave extra time for confirmation at runtime.
        if time_s - pair.end > PAIR_TRAIN_RELEASE_S:
            continue
        if click:
            nearest = min(
                ((abs(pair.end - label_end), i) for i, (label_start, label_end) in enumerate(spans)
                 if abs(pair.end - label_end) <= .21 and abs(pair.start - label_start) < .32),
                default=None,
            )
            if nearest is None:
                continue
            key = nearest[1]
        else:
            if pair.end - anchor > .22:
                anchor = pair.end
            key = anchor
        by_release.setdefault(key, []).append(pair.features)
    if click:
        for i, (start, end) in enumerate(spans):
            if i not in by_release:
                result = auto.confirmed_features(signals, start, end, MAX_SAMPLE_GAP_S)
                if result is not None:
                    features, _ = result
                    by_release[i] = [features]
    return list(by_release.values())


def pair_replay_result(model, frames, spans, duration, click):
    detector = PairTrigger(PAIR_THRESHOLD)
    fired = []
    clear_frames = [(t, pair) for t, pair in frames if pair.clear_pulses]
    if clear_frames:
        probabilities = model.predict_proba([pair.features for _, pair in clear_frames])[:, 1]
        fired = [t for (t, pair), p in zip(clear_frames, probabilities) if detector.step(t, pair.end, p)]
    if not click:
        return 0, 0, len(fired), duration, 0
    unmatched = [end for _, end in spans]
    for t in fired:
        match = next((end for end in unmatched if end - .10 <= t <= end + .65), None)
        if match is not None:
            unmatched.remove(match)
    hits = len(spans) - len(unmatched)
    return hits, len(spans), 0, 0.0, len(fired) - hits


def evaluate_pairs(recordings):
    groups = sorted({record.group for record in recordings})
    results = [[] for _ in PAIR_REPLAY_PHASES]
    for group in groups:
        train = [rec for rec in recordings if rec.group != group]
        if len({rec.click for rec in train if rec.examples}) < 2:
            print(f"Skipping group {group} because the other groups lack one of the training classes.")
            continue
        model = fit_pairs(train)
        for record in (rec for rec in recordings if rec.group == group):
            for result, (frames, duration) in zip(results, record.replays):
                result.append(pair_replay_result(model, frames, record.spans, duration, record.click))
    for phase, result in zip(PAIR_REPLAY_PHASES, results):
        if not result:
            continue
        hits, total, false_clicks, seconds, unmatched = map(sum, zip(*result))
        print(f"Held-out streaming replay (+{phase * 1000:.0f} ms): {hits}/{total} auto-labelled candidates matched, "
              f"{false_clicks} false clicks over {seconds / 60:.1f} minutes of non-click recordings, "
              f"{unmatched} without a matching label in click recordings.")


def train_automatic(folders):
    recordings = []
    labels = {}
    loaded = {}
    for name, folder in folders.items():
        if name.lower().startswith(("click_", *BACKGROUND_PREFIXES)):
            loaded[name] = [read_watch_csv(folder, channel) for channel in ("acceleration", "gyroscope", "gravity")]
    strong_level = auto.training_strong_level(
        [signals for name, signals in loaded.items() if name.lower().startswith("click_")], MAX_SAMPLE_GAP_S)
    print(f"Pulse strength threshold from the training click recordings: {strong_level:.3f}")
    for name, signals in loaded.items():
        click = name.lower().startswith("click_")
        spans = auto.find_fist_intervals(*signals, MAX_SAMPLE_GAP_S, strong_level) if click else []
        replays = [replay_pairs(signals, phase, strong_level) for phase in PAIR_REPLAY_PHASES]
        examples = pair_examples(signals, click, spans, replays)
        recordings.append(PairRecording(default_group(name), click, spans, replays, examples))
        if click:
            labels[name] = spans
            print(f"{name}: {len(spans)} automatic fist-release candidates, {len(examples)} seen with usable context.")
    model = fit_pairs(recordings)
    evaluate_pairs(recordings)
    return {"model": model, "mode": "confirmed_pairs", "threshold": PAIR_THRESHOLD, "label_source": "auto",
            "strong_level": strong_level}, labels


class WatchClicker:
    def __init__(self, source):
        import joblib

        trained = joblib.load(model_path(MODEL_FILE))
        self.model = trained["model"]
        self.with_context = trained.get("mode") == "confirmed_pairs"
        self.pair_mode = self.with_context or trained.get("mode") == "pairs"
        release_path = model_path(release.MODEL_FILE)
        self.release_model = joblib.load(release_path) if self.with_context and release_path.is_file() else None
        if self.pair_mode:
            if "strong_level" not in trained:
                raise ValueError(f"{MODEL_FILE.name} is from an older version. Retrain it with "
                                 "python3 project/watch_click_model.py --auto-label")
            self.strong_level = trained["strong_level"]
            self.pair_trigger = PairTrigger(trained["threshold"])
            self.duration = auto.HISTORY_S
            self.resume_time = -math.inf
        else:
            self.model.n_jobs = 1
            self.duration = trained["window_s"]
            self.detector = cm.Detector()
        self.source = source
        source.history_s = max(source.history_s, self.duration + 0.5)
        self.next_time = self.last_time = None
        self.p = 0.0

    def update(self):
        if self.pair_mode:
            return self.update_pair()
        ta, a, tg, g = self.source.recent()
        if min(len(ta), len(tg)) < 2:
            self.p = 0.0
            self.detector.run = 0
            self.next_time = None
            return False, None, 0.0
        now = min(ta[-1], tg[-1])
        if self.last_time is not None and now < self.last_time:
            self.detector = cm.Detector()
            self.next_time = None
        self.last_time = now
        batch_timeout = getattr(self.source, "timing", DEFAULT_TIMING).stale_s
        if self.next_time is None or now - self.next_time > batch_timeout:
            self.next_time = now
            self.detector.run = 0
        fired = False
        while self.next_time <= now:
            features = window_features(ta, a, tg, g, self.next_time, self.duration)
            if features is None:
                self.detector.run = 0
                self.p = 0.0
            else:
                self.p = self.model.predict_proba(features[None])[0, 1]
                fired |= self.detector.step(self.next_time, self.p)
            self.next_time += cm.STEP_S
        return fired, now, 0.0

    def update_pair(self):
        histories = self.source.watch_history()
        if any(len(signal) < 2 for signal in histories):
            self.p = 0.0
            self.pair_trigger.run = 0
            self.next_time = None
            return False, None, 0.0
        now = min(signal[-1, 0] for signal in histories)
        if self.last_time is not None and now < self.last_time:
            self.pair_trigger = PairTrigger(self.pair_trigger.threshold)
            self.next_time = None
        self.last_time = now
        batch_timeout = getattr(self.source, "timing", DEFAULT_TIMING).stale_s
        if self.next_time is None or now - self.next_time > batch_timeout:
            self.next_time = now
            self.pair_trigger.run = 0
            # A release already present when the stream resumes may have happened during an outage.
            self.resume_time = now
        fired = False
        while self.next_time <= now:
            history = pair_history(histories, self.next_time)
            pair = auto.latest_pair(history, MAX_SAMPLE_GAP_S, self.next_time, strong_level=self.strong_level,
                                    with_context=self.with_context) if history is not None else None
            if pair is None or not pair.clear_pulses or pair.end <= self.resume_time:
                self.p = 0.0
                self.pair_trigger.run = 0
            else:
                self.p = self.model.predict_proba(pair.features[None])[0, 1]
                fired |= self.pair_trigger.step(self.next_time, pair.end, self.p)
            if not fired and self.release_model is not None and history is not None:
                minimum_release = max(self.resume_time, self.pair_trigger.last_click + WATCH_CLICK_COOLDOWN_S)
                extra = release.strongest_release(self.release_model, history, self.next_time, minimum_release)
                if extra is not None:
                    self.pair_trigger.last_click, self.p = extra
                    self.pair_trigger.run = 0
                    fired = True
            self.next_time += cm.STEP_S
        return fired, now, 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "watch_data")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--labels", type=Path, help="CSV of independently timed fist releases")
    mode.add_argument("--auto-label", action="store_true", help="infer candidate click times from Click_ folders")
    parser.add_argument("--save-labels", type=Path, help="write auto-labelled times used for training to CSV")
    parser.add_argument("--output", type=Path, default=MODEL_FILE)
    args = parser.parse_args()
    if args.save_labels and not args.auto_label:
        parser.error("--save-labels requires --auto-label")
    try:
        folders = {folder.name: folder for folder in sorted(args.data.iterdir()) if folder.is_dir()}
        if args.auto_label:
            trained, used_labels = train_automatic(folders)
            summary = f"{sum(map(len, used_labels.values()))} auto-labelled pairs"
        else:
            labels, groups = read_labels(args.labels, folders)
            window = max(1.0, max(e - s for spans in labels.values() for s, e in spans) + RELEASE_MARGIN_S)
            recordings = []
            for name, folder in folders.items():
                spans = labels.get(name, [])
                if spans or name.lower().startswith(BACKGROUND_PREFIXES):
                    time_grid, f, y = build_windows(folder, spans, window)
                    if len(time_grid):
                        recordings.append((groups.get(name, default_group(name)), time_grid, f, y, spans))
            model = fit(recordings)
            evaluate(recordings)
            trained = {"model": model, "window_s": window, "label_source": "manual"}
            summary = f"{len(recordings)} recordings ({window:.2f}s window)"
    except (OSError, ValueError) as error:
        parser.error(str(error))

    import joblib

    if args.save_labels:
        with args.save_labels.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("recording", "start_s", "end_s", "group", "source"))
            for name, spans in used_labels.items():
                writer.writerows((name, f"{start:.3f}", f"{end:.3f}", default_group(name), "auto")
                                 for start, end in spans)
    joblib.dump(trained, args.output)
    print(f"Saved watch click model to {args.output} from {summary}.")


if __name__ == "__main__":
    main()
