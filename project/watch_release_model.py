"""Features for a wrist release classifier based on one motion window."""

from pathlib import Path

import numpy as np

import click_model as cm
import watch_auto_labels as auto

LOOK_BACK_S = .84
LOOK_AHEAD_S = .28
MAX_GAP_S = .12
MODEL_FILE = Path(__file__).with_suffix(".joblib")
FAST_RELEASE_AGE_S = .35
FAST_RELEASE_SCORE = .985
CONFIRMED_RELEASE_AGE_S = .46
CONFIRMED_RELEASE_SCORE = .95


def release_windows(signals, earliest=-np.inf, latest=np.inf):
    """Return candidate release times, pulse strengths, and model inputs."""
    t, covered, envelope, valid = auto._envelope(signals, MAX_GAP_S)
    if not valid.any():
        return []
    acceleration, gyro, gravity = [auto._resample(signal, t) for signal in signals]
    gravity /= np.maximum(1e-9, np.linalg.norm(gravity, axis=1, keepdims=True))
    spin = np.linalg.norm(gyro, axis=1)
    before, after = round(LOOK_BACK_S * cm.FS), round(LOOK_AHEAD_S * cm.FS)
    result = []
    for index in auto._acceleration_peaks(envelope, .28):
        if not earliest <= t[index] <= latest:
            continue
        if index < before or index + after >= len(t) or not covered[index - before:index + after].all():
            continue
        strength = envelope[index]
        pulse = envelope[index - 9:index + 11]
        earlier = envelope[index - 75:index - 16]
        preceding = envelope[index - 29:index - 11]
        following = envelope[index + 12:index + 27]
        local_gravity = gravity[index - 42:index + after]
        center = local_gravity[:12].mean(axis=0)
        center /= max(1e-9, np.linalg.norm(center))
        tilt = np.rad2deg(np.arccos(np.clip(local_gravity @ center, -1., 1.)))
        rotation = np.cumsum(gyro[index - 35:index + after], axis=0) / cm.FS
        jerk = np.linalg.norm(np.diff(acceleration[index - 10:index + 11], axis=0), axis=1) * cm.FS
        spin_peak = np.max(spin[index - 8:index + 12])
        clean = max(.05, np.median(preceding))
        features = np.log1p([
            strength,
            strength / clean,
            strength / max(.05, np.max(earlier)),
            strength / max(.05, np.median(following)),
            np.mean(pulse > .55 * strength),
            np.mean(jerk) / strength,
            np.mean(spin[index - 40:index - 12]),
            spin_peak,
            strength / max(.1, spin_peak),
            np.max(tilt),
            tilt[-1],
            np.linalg.norm(np.ptp(rotation, axis=0)),
            np.linalg.norm(rotation[-1]),
        ])
        result.append((float(t[index]), float(strength), features))
    return result


def strongest_release(model, signals, time_s, minimum_release):
    """Fire strong releases early and allow lower scores after the regular confirmation period."""
    latest = time_s - FAST_RELEASE_AGE_S
    earliest = max(minimum_release, time_s - CONFIRMED_RELEASE_AGE_S - 1.5 * cm.STEP_S)
    if earliest > latest:
        return None
    candidates = release_windows(signals, earliest, latest)
    if not candidates:
        return None
    probabilities = model.predict_proba([row[2] for row in candidates])[:, 1]
    confirmed = []
    for (stamp, _, _), score in zip(candidates, probabilities):
        threshold = FAST_RELEASE_SCORE if stamp > time_s - CONFIRMED_RELEASE_AGE_S else CONFIRMED_RELEASE_SCORE
        if score >= threshold:
            confirmed.append((stamp, float(score)))
    return max(confirmed, key=lambda candidate: candidate[1], default=None)
