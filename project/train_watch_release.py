"""Rebuild the Wear OS release classifier from cue-marked watch recordings."""

import argparse
import csv
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from watch_release_model import MODEL_FILE, release_windows
from watch_source import read_watch_csv


HERE = Path(__file__).resolve().parent
CHANNELS = {
    "watch accelerometer": "acceleration",
    "watch gyroscope": "gyroscope",
    "watch gravity": "gravity",
}


def json_lines(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def load_capture(folder):
    """Align watch sample timestamps with the Mac's cue timestamps."""
    events = list(json_lines(folder / "events.jsonl"))
    ready = next((event for event in events if event["name"] == "ready"), None)
    if ready is None:
        raise ValueError("The cue log needs a ready event.")
    origin = ready["time"]
    releases = [(event["trial"], (event["time"] - origin) / 1e9)
                for event in events if event["name"] == "release"]
    if not releases:
        raise ValueError("The cue log needs at least one release event.")

    samples = {channel: {} for channel in CHANNELS.values()}
    offsets = []
    for packet in json_lines(folder / "watch.jsonl"):
        if not packet["rows"]:
            continue
        offsets.append(packet["arrival"] - max(row["time"] for row in packet["rows"]))
        for row in packet["rows"]:
            if row["name"] in CHANNELS:
                samples[CHANNELS[row["name"]]][row["time"]] = tuple(row["values"][axis] for axis in "xyz")

    if not offsets or any(len(stream) < 2 for stream in samples.values()):
        raise ValueError("The capture needs usable acceleration, gyroscope, and gravity samples.")
    offset = int(np.quantile(offsets, .20))
    signals = [np.array([((stamp + offset - origin) / 1e9, *vector)
                         for stamp, vector in sorted(stream.items())])
               for stream in samples.values()]
    return signals, releases


def label_releases(signals, releases):
    candidates = release_windows(signals)
    positives, negatives, labels = [], [], []
    for trial, cue in releases:
        block = [row for row in candidates if cue - 1.1 <= row[0] < cue + 1.8]
        peak = max((row for row in block if cue - .02 <= row[0] <= cue + 1),
                   key=lambda row: row[1], default=None)
        if peak is None:
            raise ValueError(f"No release candidate near the cue for trial {trial}.")
        stamp, strength, features = peak
        positives.append(features)
        labels.append((trial, cue, stamp, strength))
        # Use closures and later quiet motion as negatives. Leave the neighboring
        # peaks around the selected release unlabelled.
        negatives.extend(features for time, _, features in block if time < cue - .04 or time > stamp + .5)
    return positives, negatives, labels


def steering_negatives(folder):
    for recording in sorted(folder.iterdir()):
        # Reserve the fourth recording round and ignore the separate click corpus.
        if not recording.is_dir() or recording.name.startswith("Click_") or "_4-" in recording.name:
            continue
        signals = [read_watch_csv(recording, channel) for channel in CHANNELS.values()]
        yield from (features for _, _, features in release_windows(signals))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, default=HERE / "watch_trials" / "click-cued-12")
    parser.add_argument("--steering-data", type=Path, default=HERE / "watch_data")
    parser.add_argument("--output", type=Path, default=MODEL_FILE)
    parser.add_argument("--save-labels", type=Path, help="Write cue-derived labels to a CSV file")
    args = parser.parse_args()

    try:
        signals, releases = load_capture(args.capture)
        positives, cue_negatives, labels = label_releases(signals, releases)
        negatives = list(steering_negatives(args.steering_data)) + cue_negatives
        if not negatives:
            raise ValueError("No negative examples were found.")
        model = make_pipeline(StandardScaler(), LogisticRegression(C=.3, class_weight="balanced"))
        model.fit(positives + negatives, [1] * len(positives) + [0] * len(negatives))
        if args.save_labels:
            with args.save_labels.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream, lineterminator="\n")
                writer.writerow(("trial", "cue_s", "release_peak_s", "peak_strength_m_s2"))
                writer.writerows((trial, f"{cue:.9f}", f"{stamp:.9f}", f"{strength:.9f}")
                                 for trial, cue, stamp, strength in labels)
        joblib.dump(model, args.output)
    except (KeyError, OSError, ValueError) as error:
        parser.error(str(error))

    print(f"Saved {args.output} using {len(positives)} cue-labelled releases and {len(negatives)} negatives.")


if __name__ == "__main__":
    main()
