"""Summarise the CSVs from study.html (the new-user evaluation).

Usage:
  python analyze_study.py                       every CSV in project/study_data/
  python analyze_study.py a.csv some_folder/    these files / folders
  python analyze_study.py --out summary.csv     also save the per-participant numbers as CSV

Prints Markdown tables to paste into the report: per participant, by target size, by direction,
and overall. Completion time runs from the target appearing to the hit, retries included;
timed-out trials are counted separately and left out of the times. Counts are shown next to
rates because the samples are small. Only the standard library is used.
"""
import argparse
import csv
import glob
import os
import statistics
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DIR = os.path.join(HERE, "study_data")


def load(paths):
    files = []
    for p in paths:
        files += sorted(glob.glob(os.path.join(p, "*.csv"))) if os.path.isdir(p) else [p]
    rows = []
    for f in files:
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh):
                r["file"] = os.path.basename(f)
                rows.append(r)
    return files, rows


def as_int(v):
    return int(float(v)) if v not in ("", None) else 0


def trial_stats(trials):
    hits = [t for t in trials if t["outcome"] == "hit"]
    return {
        "n": len(trials),
        "hits": len(hits),
        "timeouts": sum(t["outcome"] == "timeout" for t in trials),
        "first_try": sum(as_int(t["misclicks"]) == 0 for t in hits),     # hit with no misclick before it
        "misclicks": sum(as_int(t["misclicks"]) for t in trials),
        "stray": sum(as_int(t["pre_clicks"]) for t in trials),           # clicks while returning to the centre
        "times": [float(t["time_s"]) for t in hits],
    }


def noclick_stats(rows):
    nc = [r for r in rows if r["phase"] == "noclick"]
    clicks = sum(as_int(r["clicks"]) for r in nc)
    minutes = sum(float(r["duration_s"] or 0) for r in nc) / 60
    return clicks, minutes


def pct(a, b):
    return "-" if not b else f"{100 * a / b:.0f}% ({a}/{b})"


def fnum(x, d=2):
    return "-" if x is None else f"{x:.{d}f}"


def median(xs):
    return statistics.median(xs) if xs else None


def mean(xs):
    return statistics.mean(xs) if xs else None


def rate(clicks, minutes):
    return "-" if minutes <= 0 else f"{clicks} in {minutes:.1f} min ({clicks / minutes:.2f}/min)"


def table(header, body):
    print("| " + " | ".join(header) + " |")
    print("|" + "|".join("---" for _ in header) + "|")
    for r in body:
        print("| " + " | ".join(str(c) for c in r) + " |")
    print()


def check(rows):
    """Warn about sessions that may need to be left out or re-run."""
    sessions = defaultdict(set)
    for r in rows:
        sessions[r["participant"]].add(r["session"])
    for p, ss in sorted(sessions.items()):
        if len(ss) > 1:
            print(f"Note: {p} has {len(ss)} sessions ({', '.join(sorted(ss))}); they are combined.", file=sys.stderr)
    for p, s in sorted({(r["participant"], r["session"]) for r in rows}):
        rs = [r for r in rows if r["participant"] == p and r["session"] == s]
        end = [r for r in rs if r["phase"] == "end"]
        n = sum(r["phase"] == "trial" for r in rs)
        if not end:
            print(f"Note: {p} {s} has no end row (browser closed?), {n} trials.", file=sys.stderr)
        elif end[0]["outcome"] == "aborted":
            print(f"Note: {p} {s} was stopped early, {n} trials.", file=sys.stderr)
        if not any(r["phase"] == "noclick" for r in rs):
            print(f"Note: {p} {s} has no no-click phase.", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", default=[DEFAULT_DIR], help="CSV files or folders")
    ap.add_argument("--out", help="save the per-participant numbers to this CSV")
    args = ap.parse_args()

    files, rows = load(args.paths)
    if not rows:
        sys.exit(f"No study CSVs found in {', '.join(args.paths)}")
    check(rows)
    trials = [r for r in rows if r["phase"] == "trial"]
    people = sorted({r["participant"] for r in rows})
    print(f"{len(files)} files, {len(people)} participants, {len(trials)} trials\n")

    # ---- per participant ----
    print("## Per participant\n")
    body, out, medians = [], [], []
    for p in people:
        rp = [r for r in rows if r["participant"] == p]
        s = trial_stats([r for r in rp if r["phase"] == "trial"])
        nc_clicks, nc_min = noclick_stats(rp)
        session_min = sum(float(r["duration_s"] or 0) for r in rp if r["phase"] == "end") / 60
        m = median(s["times"])
        if m is not None:
            medians.append(m)
        body.append([p, pct(s["hits"], s["n"]), pct(s["first_try"], s["n"]), s["timeouts"],
                     f"{s['misclicks']} ({s['misclicks'] / s['n']:.2f}/trial)" if s["n"] else "-",
                     fnum(m), fnum(mean(s["times"])), rate(nc_clicks, nc_min), s["stray"], fnum(session_min, 1)])
        out.append({"participant": p, "trials": s["n"], "hits": s["hits"], "first_try_hits": s["first_try"],
                    "timeouts": s["timeouts"], "misclicks": s["misclicks"], "stray_clicks": s["stray"],
                    "median_time_s": fnum(m, 3), "mean_time_s": fnum(mean(s["times"]), 3),
                    "noclick_clicks": nc_clicks, "noclick_min": f"{nc_min:.3f}", "session_min": f"{session_min:.2f}"})
    table(["Participant", "Hits", "Hit on first click", "Timeouts", "Misclicks", "Median time (s)",
           "Mean time (s)", "No-click phase: unintended clicks", "Stray clicks at centre", "Session (min)"], body)

    # ---- by target size and by direction ----
    for title, key, unit in [("By target size", "size_px", " px"), ("By direction (0 = right, 90 = up)", "direction_deg", "°")]:
        print(f"## {title}\n")
        groups = defaultdict(list)
        for t in trials:
            groups[float(t[key])].append(t)
        body = []
        for k in sorted(groups):
            s = trial_stats(groups[k])
            body.append([f"{k:g}{unit}", pct(s["hits"], s["n"]), s["timeouts"],
                         f"{s['misclicks'] / s['n']:.2f}", fnum(median(s["times"])), fnum(mean(s["times"]))])
        table(["Target", "Hits", "Timeouts", "Misclicks/trial", "Median time (s)", "Mean time (s)"], body)

    # ---- overall ----
    print("## Overall\n")
    s = trial_stats(trials)
    nc_clicks, nc_min = noclick_stats(rows)
    sd = f" ± {statistics.stdev(medians):.2f} (SD)" if len(medians) > 1 else ""
    body = [
        ["Participants", len(people)],
        ["Hits", pct(s["hits"], s["n"])],
        ["Hit on first click", pct(s["first_try"], s["n"])],
        ["Timeouts", pct(s["timeouts"], s["n"])],
        ["Misclicks", f"{s['misclicks']} ({s['misclicks'] / s['n']:.2f}/trial)" if s["n"] else "-"],
        ["Completion time, all hits pooled: median (s)", fnum(median(s["times"]))],
        ["Completion time, mean of participant medians (s)", fnum(mean(medians)) + sd],
        ["No-click phase: unintended clicks", rate(nc_clicks, nc_min)],
        ["Stray clicks at centre (between trials)", s["stray"]],
    ]
    table(["Measure", "Value"], body)

    if args.out:
        with open(args.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(out[0]))
            w.writeheader()
            w.writerows(out)
        print(f"Saved per-participant numbers to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
