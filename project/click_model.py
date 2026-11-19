"""AirCursor Part 3: click classifier (double wrist twist vs. everything else).

Data: phyphox exports (Accelerometer.csv + Gyroscope.csv), one folder per recording.
  Click recordings (folder name starts with "B_" or "click"): the click gestures are found
  automatically as clusters of fast rotation peaks; the rest of the recording counts as non-click.
  Every other folder is non-click only (everyday motion, other gestures).

Usage:
  python click_model.py                      train on all folders in pilot/ and data/, report, save model
  python click_model.py pilot/B_twist data/x evaluate/train on the given folders only

Windows of WIN_S seconds every STEP_S seconds go to a random forest. A window is a click if it
contains both rotation peaks of a gesture, non-click if it stays clear of every gesture; windows
in between are left out.
Features use magnitudes and spreads, not signed values, so they do not depend on which way the
phone is strapped on (e.g. flipped 180 degrees).
"""
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = os.path.join(HERE, "click_model.joblib")

FS = 100.0            # resample everything to this rate (Hz)
WIN_S = 2.5           # classifier window (a double twist takes about 1.5-2.3 s)
STEP_S = 0.1          # window step (training and live)
SKIP_START_S = 3.0    # ignore the start of each recording (sync shakes, getting ready)
PEAK_RAD_S = 2.0      # gyro magnitude that counts as a fast rotation peak
CLUSTER_GAP_S = 1.8   # peaks closer than this belong to the same gesture
CORE_MARGIN_S = 0.15  # a click window must contain both peaks with this margin
PAD_S = 0.5           # non-click windows stay this far away from the peaks
# live detector
P_CLICK = 0.6         # probability needed
K_CONSEC = 2          # for this many consecutive windows
COOLDOWN_S = 1.5      # no second click within this time
P_REARM = 0.3         # the probability must fall below this before the next click


# ---------------- loading ----------------
def _read_csv(path):
    a = np.loadtxt(path, delimiter=",", skiprows=1)
    return a[:, 0], a[:, 1:4]


def resample(t_acc, acc, t_gyr, gyr, t0=None, t1=None):
    """Put accelerometer and gyroscope on one FS grid."""
    t0 = max(t_acc[0], t_gyr[0]) if t0 is None else t0
    t1 = min(t_acc[-1], t_gyr[-1]) if t1 is None else t1
    t = np.arange(t0, t1, 1 / FS)
    A = np.stack([np.interp(t, t_acc, acc[:, i]) for i in range(3)], 1)
    G = np.stack([np.interp(t, t_gyr, gyr[:, i]) for i in range(3)], 1)
    return t, A, G


def load_recording(folder):
    ta, a = _read_csv(os.path.join(folder, "Accelerometer.csv"))
    tg, g = _read_csv(os.path.join(folder, "Gyroscope.csv"))
    return resample(ta, a, tg, g)


def is_click_recording(folder):
    name = os.path.basename(os.path.normpath(folder)).lower()
    return name.startswith("b_") or name.startswith("click")


def find_gestures(t, G):
    """Click gestures in a click recording: clusters of >= 2 fast rotation peaks."""
    m = np.linalg.norm(G, axis=1)
    above = np.where((m > PEAK_RAD_S) & (t > t[0] + SKIP_START_S))[0]
    peaks = []                      # one time per burst above the threshold
    for i in above:
        if not peaks or t[i] - peaks[-1] > 0.3:
            peaks.append(t[i])
    clusters = []
    for p in peaks:
        if clusters and p - clusters[-1][-1] < CLUSTER_GAP_S:
            clusters[-1].append(p)
        else:
            clusters.append([p])
    return [(c[0], c[-1]) for c in clusters if len(c) >= 2]     # first and last peak time


# ---------------- features ----------------
def features(A, G):
    """Feature vector for one window (rows = samples at FS)."""
    gm = np.linalg.norm(G, axis=1)
    am = np.linalg.norm(A, axis=1)
    f = []
    for s in list(G.T) + [gm, am - 9.81] + list(A.T):
        d = np.diff(s)
        f += [s.std(), np.abs(s).max(), s.max() - s.min(), np.abs(d).mean()]
    n = len(gm)
    edge = max(1, int(0.3 * FS))
    f += [gm[:edge].mean(), gm[-edge:].mean(), gm[edge:-edge].mean()]      # quiet before/after?
    # number of separate bursts and the time between the two strongest
    bursts, idx = [], np.where(gm > 1.5)[0]
    for i in idx:
        if not bursts or i - bursts[-1][-1] > 0.25 * FS:
            bursts.append([i])
        else:
            bursts[-1].append(i)
    f.append(len(bursts))
    if len(bursts) >= 2:
        tops = sorted(bursts, key=lambda b: -gm[b].max())[:2]
        f.append(abs(tops[0][int(np.argmax(gm[tops[0]]))] - tops[1][int(np.argmax(gm[tops[1]]))]) / FS)
    else:
        f.append(0.0)
    e = (G ** 2).sum(0)
    f.append(e.max() / (e.sum() + 1e-9))        # how much of the rotation is about one axis
    f.append(np.argmax(gm) / n)                 # where the strongest rotation is in the window
    return np.array(f, dtype=float)


def windows(t, A, G):
    """(end_time, feature_vector) for every window."""
    w, step = int(WIN_S * FS), int(STEP_S * FS)
    out = []
    for e in range(w, len(t) + 1, step):
        out.append((t[e - 1], features(A[e - w:e], G[e - w:e])))
    return out


def labelled_windows(folder):
    t, A, G = load_recording(folder)
    gest = find_gestures(t, G) if is_click_recording(folder) else []
    X, y, ends = [], [], []
    for end, f in windows(t, A, G):
        start = end - WIN_S
        if start < t[0] + SKIP_START_S:
            continue
        inside = any(s - CORE_MARGIN_S >= start and e + CORE_MARGIN_S <= end for s, e in gest)
        touches = any(s - PAD_S < end and e + PAD_S > start for s, e in gest)
        label = 1 if inside else (0 if not touches else -1)     # -1: cuts a gesture, not trained on
        X.append(f), y.append(label), ends.append(end)
    return np.array(X), np.array(y), np.array(ends), gest


# ---------------- detector (shared by evaluation and live use) ----------------
class Detector:
    """Fires once per gesture: K_CONSEC windows above P_CLICK, then it waits until the
    probability has dropped below P_REARM again (and COOLDOWN_S has passed)."""

    def __init__(self):
        self.run, self.last_click, self.armed = 0, -1e9, True

    def step(self, t, p):
        """Feed one window probability; returns True when a click fires."""
        if p < P_REARM:
            self.armed = True
        self.run = self.run + 1 if p >= P_CLICK else 0
        if self.armed and self.run >= K_CONSEC and t - self.last_click > COOLDOWN_S:
            self.last_click, self.run, self.armed = t, 0, False
            return True
        return False


def make_model():
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced",
                                  random_state=0, n_jobs=-1)


def evaluate(folders):
    """Cross-validated by 10-second blocks: windows near each other never sit on both sides of a split.
    The detector then runs over every window of the held-out blocks, as it would live."""
    data = {f: labelled_windows(f) for f in folders}
    X = np.concatenate([d[0] for d in data.values()])
    y = np.concatenate([d[1] for d in data.values()])
    groups, src = [], []
    for k, (f, d) in enumerate(data.items()):
        groups += [k * 1000 + int(e // 10) for e in d[2]]      # 10-second blocks
        src += [f] * len(d[1])
    groups, src = np.array(groups), np.array(src)
    from sklearn.model_selection import GroupKFold
    p = np.zeros(len(y))
    for train, test in GroupKFold(n_splits=5).split(X, y, groups):
        train = train[y[train] >= 0]
        p[test] = make_model().fit(X[train], y[train]).predict_proba(X[test])[:, 1]
    lab = y >= 0
    print(f"Windows: {lab.sum()} labelled ({int((y == 1).sum())} click). "
          f"Window accuracy {((p[lab] >= 0.5) == y[lab]).mean():.3f}")
    print("Event level (cross-validated, detector settings as in live use):")
    tot_g = tot_hit = tot_fp = 0
    tot_min = 0.0
    delays = []
    for f, d in data.items():
        m = src == f
        det, clicks = Detector(), []
        for e, pi in zip(d[2], p[m]):
            if det.step(e, pi):
                clicks.append(e)
        gest = d[3]
        hit = sum(any(s <= c <= e_ + WIN_S for c in clicks) for s, e_ in gest)
        fp = sum(not any(s <= c <= e_ + WIN_S for s, e_ in gest) for c in clicks)
        delays += [min(c for c in clicks if s <= c <= e_ + WIN_S) - e_ for s, e_ in gest
                   if any(s <= c <= e_ + WIN_S for c in clicks)]
        minutes = (d[2][-1] - d[2][0] + WIN_S) / 60 if len(d[2]) else 0
        tot_g, tot_hit, tot_fp, tot_min = tot_g + len(gest), tot_hit + hit, tot_fp + fp, tot_min + minutes
        print(f"  {os.path.basename(f):<14} gestures {len(gest):>2}  detected {hit:>2}  "
              f"false clicks {fp:>2}  ({minutes:.1f} min)")
    print(f"  total          gestures {tot_g:>2}  detected {tot_hit:>2}  false clicks {tot_fp:>2}  "
          f"({tot_min:.1f} min)")
    if delays:
        print(f"  click fires {np.median(delays):+.2f} s (median) relative to the last rotation peak "
              "(negative: before the gesture has finished)")
    return X[lab], y[lab]


def main():
    folders = sys.argv[1:] or sorted(d for d in glob.glob(os.path.join(HERE, "pilot", "*")) +
                                     glob.glob(os.path.join(HERE, "data", "*")) if os.path.isdir(d))
    print("Recordings:", ", ".join(os.path.basename(f) + (" (click)" if is_click_recording(f) else "")
                                   for f in folders))
    X, y = evaluate(folders)
    import joblib
    model = make_model().fit(X, y)
    joblib.dump(model, MODEL_FILE)
    print("Model trained on all windows and saved to", MODEL_FILE)


if __name__ == "__main__":
    main()
