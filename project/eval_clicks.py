"""Replay every Wear OS recording through the shipped click detector, as in live use.

Each recording in project/watch_data is streamed into WatchClicker (pair classifier plus
release classifier) in fixed batches, 100 ms by default like the live HTTP push.

Click_ recordings: a detected fist is a click within 0.65 s of an automatically labelled
release in watch_click_auto_labels.csv. Other recordings are steering without intended
clicks, so every click there is a false click.

    python project/eval_clicks.py               # full system, 100 ms batches
    python project/eval_clicks.py --batch 1.0   # 1 s batches
    python project/eval_clicks.py --no-release  # pair classifier only

The bundled models were trained on all four sessions, so this replay is not held out.
For the held-out pair classifier (leave one session out), run
    python project/watch_click_model.py --auto-label
"""

import argparse
import csv
from pathlib import Path

import numpy as np

import watch_click_model as wcm
from watch_source import DEFAULT_TIMING, read_watch_csv

HERE = Path(__file__).resolve().parent
MATCH_S = .65


class ReplaySource:
    """Serves the samples received up to `now`, like the live source."""

    def __init__(self, signals):
        self.signals, self.now, self.history_s, self.timing = signals, 0., 4., DEFAULT_TIMING

    def watch_history(self):
        return [x[np.searchsorted(x[:, 0], self.now - self.history_s):
                  np.searchsorted(x[:, 0], self.now, side="right")] for x in self.signals]


def read_labels(path):
    labels = {}
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            labels.setdefault(row["recording"], []).append(float(row["end_s"]))
    return labels


def replay(folder, batch_s, use_release):
    signals = [read_watch_csv(folder, name) for name in ("acceleration", "gyroscope", "gravity")]
    source = ReplaySource(signals)
    detector = wcm.WatchClicker(source)
    if not use_release:
        detector.release_model = None
    start = max(x[0, 0] for x in signals)
    stop = min(x[-1, 0] for x in signals)
    clicks = []
    for t in np.arange(start + batch_s, stop, batch_s):
        source.now = t
        fired, _, _ = detector.update()
        if fired:
            clicks.append(detector.pair_trigger.last_click)
    return clicks, (stop - start) / 60


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=HERE / "watch_data")
    parser.add_argument("--labels", type=Path, default=HERE / "watch_click_auto_labels.csv")
    parser.add_argument("--batch", type=float, default=.1, help="push period in seconds (default 0.1)")
    parser.add_argument("--no-release", action="store_true", help="disable the release classifier")
    args = parser.parse_args()

    labels = read_labels(args.labels)
    hits = labelled = extra = false = 0
    steer_min = 0.
    for folder in sorted(p for p in args.data.iterdir() if p.is_dir()):
        clicks, minutes = replay(folder, args.batch, not args.no_release)
        if folder.name.lower().startswith("click_"):
            unmatched = list(labels.get(folder.name, []))
            matched = 0
            for t in clicks:
                near = next((e for e in unmatched if abs(t - e) <= MATCH_S), None)
                if near is not None:
                    unmatched.remove(near)
                    matched += 1
            n = len(labels.get(folder.name, []))
            hits += matched
            labelled += n
            extra += len(clicks) - matched
            print(f"{folder.name:40s} click  {minutes:4.1f} min  fists detected {matched}/{n}, extra clicks {len(clicks) - matched}")
        else:
            false += len(clicks)
            steer_min += minutes
            print(f"{folder.name:40s} steer  {minutes:4.1f} min  false clicks {len(clicks)}")
    print()
    print(f"Fists detected: {hits}/{labelled} ({hits / max(1, labelled):.0%}), "
          f"extra clicks in Click recordings: {extra}")
    print(f"False clicks while steering: {false} in {steer_min:.1f} min")


if __name__ == "__main__":
    main()
