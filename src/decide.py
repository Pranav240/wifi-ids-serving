"""The A/B rule of PLAN.md section 4. Written and tagged before any result existed."""
import math

import numpy as np

from src.config import AB_ACC_MARGIN, AB_ALPHA, AB_BOOTSTRAP, AB_CHUNK, AB_SPEED_MARGIN, SEED


def needed_per_arm(accuracy, power_z=1.2816):
    """Windows per version to show a loss below the margin (one-sided, 90% power)."""
    from statistics import NormalDist
    z = NormalDist().inv_cdf(1 - AB_ALPHA / 2) + power_z
    return math.ceil(z**2 * 2 * accuracy * (1 - accuracy) / AB_ACC_MARGIN**2)


def interval(samples):
    lo, hi = np.quantile(samples, [AB_ALPHA / 2, 1 - AB_ALPHA / 2])
    return [float(lo), float(hi)]


def latency_ratio(ms, challenger, rng):
    """Challenger p50 / champion p50, resampling runs of consecutive requests."""
    ms, challenger = np.asarray(ms, float), np.asarray(challenger, bool)
    point = float(np.median(ms[challenger]) / np.median(ms[~challenger]))
    chunks = np.array_split(np.arange(len(ms)), max(1, len(ms) // AB_CHUNK))
    out = np.empty(AB_BOOTSTRAP)
    for i in range(AB_BOOTSTRAP):
        idx = np.concatenate([chunks[j] for j in rng.integers(len(chunks), size=len(chunks))])
        m, c = ms[idx], challenger[idx]
        out[i] = np.median(m[c]) / np.median(m[~c])
    return point, interval(out)


def accuracy_difference(correct, challenger, group, rng):
    """Challenger minus champion, resampling blocks of neighbouring windows."""
    correct, challenger = np.asarray(correct, float), np.asarray(challenger, bool)
    _, g = np.unique(group, return_inverse=True)
    n = g.max() + 1
    parts = [np.bincount(g, w, n) for w in (correct * challenger, challenger * 1.0,
                                            correct * ~challenger, ~challenger * 1.0)]
    diff = lambda p: p[0] / p[1] - p[2] / p[3]
    out = np.empty(AB_BOOTSTRAP)
    for i in range(AB_BOOTSTRAP):
        times = np.bincount(rng.integers(n, size=n), minlength=n)
        out[i] = diff([times @ p for p in parts])
    return float(diff([p.sum() for p in parts])), interval(out)


def outcome(ratio_ci, acc_ci):
    worse = acc_ci[0] <= -AB_ACC_MARGIN or acc_ci[1] < 0
    if ratio_ci[1] < 1 - AB_SPEED_MARGIN:
        return "trade-off" if worse else "win"
    if ratio_ci[0] > 1 + AB_SPEED_MARGIN:
        return "loss"
    if ratio_ci[0] >= 1 - AB_SPEED_MARGIN and ratio_ci[1] <= 1 + AB_SPEED_MARGIN:
        return "loss" if worse else "no difference"
    return "inconclusive"


def ab_test(ms, correct, challenger, group, seed=SEED):
    rng = np.random.default_rng(seed)
    ratio, ratio_ci = latency_ratio(ms, challenger, rng)
    acc, acc_ci = accuracy_difference(correct, challenger, group, rng)
    champion_accuracy = float(np.mean(np.asarray(correct, float)[~np.asarray(challenger, bool)]))
    arms = [int(np.sum(challenger)), int(np.sum(~np.asarray(challenger, bool)))]
    need = needed_per_arm(champion_accuracy)
    return {"outcome": outcome(ratio_ci, acc_ci), "latency_ratio_p50": ratio, "latency_ratio_ci": ratio_ci,
            "accuracy_difference": acc, "accuracy_difference_ci": acc_ci, "confidence": round(1 - AB_ALPHA, 4),
            "windows_per_version_needed": need, "enough_windows": min(arms) >= need}
