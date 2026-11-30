"""Find candidate fist releases in recordings whose folder identifies them as clicks."""

from bisect import bisect_right
from typing import NamedTuple

import numpy as np

import click_model as cm


HISTORY_S = 5.0
RECENT_RELEASE_S = .30
CONTEXT_S = .18
CONFIRMED_RELEASE_S = .45
MIN_PULSE_CONTRAST = 1.75
STRONG_QUANTILE = .90


class PairObservation(NamedTuple):
    start: float
    end: float
    features: np.ndarray
    clear_pulses: bool


def _resample(stream, times):
    return np.column_stack([np.interp(times, stream[:, 0], stream[:, axis]) for axis in (1, 2, 3)])


def _acceleration_peaks(envelope, minimum):
    maxima = np.flatnonzero((envelope[1:-1] >= minimum)
                            & (envelope[1:-1] > envelope[:-2])
                            & (envelope[1:-1] >= envelope[2:])) + 1
    peaks = []
    separation = round(.19 * cm.FS)
    for index in sorted(maxima, key=lambda i: envelope[i], reverse=True):
        if all(abs(index - other) >= separation for other in peaks):
            peaks.append(index)
    return sorted(peaks)


def _best_separated_pairs(pairs):
    """Keep the strongest sequence of non-overlapping close/release pairs."""
    pairs = sorted(pairs, key=lambda pair: (pair[1], pair[0]))
    ends = [end for _, end, _ in pairs]
    best = [0.0]
    previous = []
    chosen = []
    for i, (start, end, score) in enumerate(pairs):
        limit = min(start - .65, end - cm.COOLDOWN_S)
        prior = bisect_right(ends, limit, hi=i)
        take = best[prior] + score > best[-1]
        best.append(best[prior] + score if take else best[-1])
        previous.append(prior)
        chosen.append(take)
    result = []
    i = len(pairs)
    while i:
        if chosen[i - 1]:
            result.append(pairs[i - 1][:2])
            i = previous[i - 1]
        else:
            i -= 1
    return list(reversed(result))


def _envelope(streams, max_gap):
    """Acceleration envelope on the common time grid, with the samples usable for pulse detection."""
    start = max(stream[0, 0] for stream in streams)
    stop = min(stream[-1, 0] for stream in streams)
    t = np.arange(start, stop, 1 / cm.FS)
    covered = np.ones(len(t), dtype=bool)
    if len(t) < cm.FS * 2:
        return t, covered, np.zeros(len(t)), np.zeros(len(t), dtype=bool)
    for stream in streams:
        gaps = np.flatnonzero(np.diff(stream[:, 0]) > max_gap)
        for i in gaps:
            covered &= (t <= stream[i, 0]) | (t >= stream[i + 1, 0])
    a = _resample(streams[0], t)
    # RMS preserves small acceleration bursts while suppressing isolated noisy samples.
    kernel = np.ones(round(.08 * cm.FS))
    envelope = np.sqrt(np.convolve(np.sum(a * a, axis=1), kernel / kernel.size, mode="same"))
    valid = covered & (t >= start + .75) & (t <= stop - .15)
    return t, covered, envelope, valid


def training_strong_level(click_recordings, max_gap):
    """Pulse strength that a click must reach, from all training click recordings pooled together."""
    envelopes = []
    for streams in click_recordings:
        _, _, envelope, valid = _envelope(streams, max_gap)
        envelopes.append(envelope[valid])
    envelopes = np.concatenate(envelopes) if envelopes else np.empty(0)
    if not envelopes.size:
        raise ValueError("No usable click recording to set the pulse strength threshold.")
    return float(np.quantile(envelopes, STRONG_QUANTILE))


def find_fist_intervals(acc, gyro, gravity, max_gap, strong_level):
    """Return weak time labels, using close and release impulses during near-steady wrist pose.

    strong_level comes from the training click recordings (training_strong_level), so a pulse is
    compared with the training data rather than with the motion around it."""
    streams = (acc, gyro, gravity)
    t, covered, envelope, valid = _envelope(streams, max_gap)
    if len(t) < cm.FS * 2:
        return []

    g, pose = (_resample(stream, t) for stream in streams[1:])
    pose /= np.maximum(np.linalg.norm(pose, axis=1, keepdims=True), 1e-9)
    if not valid.any():
        return []
    baseline = np.median(envelope[valid])
    noise = 1.4826 * np.median(abs(envelope[valid] - baseline))
    minimum = max(.105, baseline + 1.8 * noise)
    strong = max(minimum, strong_level)
    envelope[~valid] = 0.0

    peaks = _acceleration_peaks(envelope, minimum)
    radius = round(.12 * cm.FS)
    transitions = {}
    for index in peaks:
        first, last = index - radius, index + radius + 1
        if first < 0 or last > len(t) or not covered[first:last].all():
            continue
        vector = np.mean(g[first:last], axis=0)
        strength = np.linalg.norm(vector)
        if strength >= .02:
            transitions[index] = vector / strength

    pairs = []
    peaks = list(transitions)
    pose_limit = np.cos(np.deg2rad(9))
    for i, left in enumerate(peaks):
        for right in peaks[i + 1:]:
            lag = t[right] - t[left]
            if lag > 2.85:
                break
            if lag < .26 or max(envelope[left], envelope[right]) < strong:
                continue
            opposition = -float(transitions[left] @ transitions[right])
            if opposition < .20:
                continue
            first, last = left - radius, right + radius
            if not covered[first:last + 1].all() or np.min(pose[first:last + 1] @ pose[first]) < pose_limit:
                continue
            # Prefer two distinct impulses rather than sustained movement between them.
            quiet = envelope[left + radius:right - radius]
            if quiet.size and np.median(quiet) > max(2 * baseline, .6 * min(envelope[left], envelope[right])):
                continue
            strength = np.log1p(envelope[[left, right]] / max(baseline, .08)).sum()
            ordering = np.log(envelope[left] / envelope[right])
            # A quiet clench can be followed by a much sharper release.
            score = strength + .8 * opposition - .25 * ordering - 2.8 - .1 * lag
            if score > .25:
                pairs.append((float(t[first]), float(t[last]), float(score)))
    return _best_separated_pairs(pairs)


def pair_features(acc, gyro, gravity, start, end):
    """Measure posture and the two short transitions of a proposed fist release."""
    t = np.arange(start, end, 1 / cm.FS)
    if len(t) < 16 or min(acc[-1, 0], gyro[-1, 0], gravity[-1, 0]) < t[-1]:
        return None

    a, g, pose = (_resample(stream, t) for stream in (acc, gyro, gravity))
    pose /= np.maximum(np.linalg.norm(pose, axis=1, keepdims=True), 1e-9)
    ref = np.mean(pose[:6], axis=0)
    ref /= max(np.linalg.norm(ref), 1e-9)
    excursion = np.rad2deg(np.arccos(np.clip(pose @ ref, -1, 1)))
    integrated = np.cumsum(g, axis=0) / cm.FS
    angle = np.rad2deg(np.linalg.norm(np.ptp(integrated, axis=0)))
    width = round(.24 * cm.FS)
    features = [np.quantile(excursion, .95), np.mean(excursion[-6:]), angle,
                np.rad2deg(np.linalg.norm(integrated[-1])), end - start]
    for pa, pg in ((a[:width], g[:width]), (a[-width:], g[-width:])):
        rms = np.sqrt(np.mean(np.sum(pa * pa, axis=1)))
        axis_rms = np.sqrt(np.mean(np.sum(pg * pg, axis=1)))
        jerk = np.linalg.norm(np.diff(pa, axis=0), axis=1).mean()
        features.extend((jerk / max(.08, rms), rms / max(.05, axis_rms)))
    return np.log1p(features)


def _high_frequency_fraction(phase):
    kernel = np.ones(7) / 7
    smoothed = np.column_stack([np.convolve(axis, kernel, mode="same") for axis in phase.T])
    # Ignore the filter's edge where the kernel extends beyond the phase.
    high = (phase - smoothed)[3:-3]
    return np.linalg.norm(high) / max(.05, np.linalg.norm(phase[3:-3]))


def confirmed_features(signals, start, end, max_gap):
    """Describe the two impulses and check how clearly they stand out from nearby motion."""
    times = np.arange(start - CONTEXT_S, end + CONTEXT_S, 1 / cm.FS)
    arrays = []
    for stream in signals:
        if times[0] < stream[0, 0] or times[-1] > stream[-1, 0]:
            return None
        lo = np.searchsorted(stream[:, 0], times[0], side="right") - 1
        hi = np.searchsorted(stream[:, 0], times[-1], side="left") + 1
        section = stream[lo:hi]
        if np.any(np.diff(section[:, 0]) > max_gap):
            return None
        arrays.append(_resample(section, times))

    base = pair_features(*signals, start, end)
    if base is None:
        return None
    acc, gyro, pose = arrays
    pose /= np.maximum(np.linalg.norm(pose, axis=1, keepdims=True), 1e-9)
    accel_size, gyro_size = np.linalg.norm(acc, axis=1), np.linalg.norm(gyro, axis=1)
    first, last = round(CONTEXT_S * cm.FS), np.searchsorted(times, end)
    before, after = np.mean(pose[:first], axis=0), np.mean(pose[last:], axis=0)
    ref = before / max(np.linalg.norm(before), 1e-9)
    excursion = np.rad2deg(np.arccos(np.clip(pose @ ref, -1, 1)))
    returned = np.rad2deg(np.arccos(np.clip(after @ ref / max(np.linalg.norm(after), 1e-9), -1, 1)))

    envelope = np.sqrt(np.convolve(accel_size ** 2, np.ones(8) / 8, mode="same"))
    width = round(.24 * cm.FS)
    close, release = slice(first, first + width), slice(last - width, last)
    middle = slice(close.stop, release.start)
    peaks_accel = [envelope[phase].max() for phase in (close, release)]
    peaks_gyro = [gyro_size[phase].max() for phase in (close, release)]
    edge_accel = [np.mean(accel_size[edge]) for edge in (slice(None, first), slice(last, None))]
    edge_gyro = [np.mean(gyro_size[edge]) for edge in (slice(None, first), slice(last, None))]
    close_rate, release_rate = np.mean(gyro[close], axis=0), np.mean(gyro[release], axis=0)
    opposition = 1 - (close_rate @ release_rate) / max(np.linalg.norm(close_rate) * np.linalg.norm(release_rate), 1e-6)
    pulse_widths = [np.mean(envelope[phase] >= .5 * peak)
                    for phase, peak in zip((close, release), peaks_accel)]
    middle_accel, middle_gyro = np.mean(envelope[middle]), np.mean(gyro_size[middle])
    gyro_rotation = np.cumsum(gyro, axis=0) / cm.FS
    turn = np.rad2deg(np.linalg.norm(np.ptp(gyro_rotation, axis=0)))
    remaining_turn = np.rad2deg(np.linalg.norm(np.sum(gyro[first:last], axis=0)) / cm.FS)
    detail = [
        np.quantile(excursion, .95), returned, np.max(excursion), turn, remaining_turn,
        max(edge_gyro), max(edge_accel), min(edge_gyro), min(edge_accel),
        min(peaks_accel) / max(.05, max(peaks_accel)), min(peaks_gyro) / max(.02, max(peaks_gyro)),
        opposition, middle_gyro / max(.02, min(peaks_gyro)), middle_accel / max(.05, min(peaks_accel)),
        max(edge_gyro) / max(.02, min(peaks_gyro)), max(edge_accel) / max(.05, min(peaks_accel)),
        *peaks_accel, *peaks_gyro, *pulse_widths,
        *(_high_frequency_fraction(values[phase]) for values in (acc, gyro) for phase in (close, release)),
    ]
    clear_pulses = min(peaks_accel) >= MIN_PULSE_CONTRAST * max(edge_accel)
    return np.r_[base, np.log1p(detail)], clear_pulses


def latest_pair(signals, max_gap, time_s, *, strong_level, with_context=False):
    """Score only a recent release against the history available at this time."""
    if any(len(signal) < 2 for signal in signals):
        return None
    pairs = find_fist_intervals(*signals, max_gap, strong_level)
    if not pairs:
        return None
    start, end = pairs[-1]
    if with_context:
        if not CONTEXT_S - 1 / cm.FS <= time_s - end <= CONFIRMED_RELEASE_S:
            return None
        result = confirmed_features(signals, start, end, max_gap)
        if result is None:
            return None
        features, clear_pulses = result
    else:
        now = min(signal[-1, 0] for signal in signals)
        if now - end > RECENT_RELEASE_S:
            return None
        features = pair_features(*signals, start, end)
        clear_pulses = True
    return PairObservation(start, end, features, clear_pulses) if features is not None else None
