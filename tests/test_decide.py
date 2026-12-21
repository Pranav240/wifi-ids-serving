import numpy as np
import pytest

from src import decide


@pytest.mark.parametrize("ratio, acc, expected", [
    ([.70, .85], [-.005, .005], "win"), ([.70, .85], [-.02, .001], "trade-off"), ([.70, .85], [-.008, -.001], "trade-off"),
    ([.95, 1.05], [-.005, .005], "no difference"), ([.95, 1.05], [-.02, -.012], "loss"),
    ([1.2, 1.4], [-.005, .005], "loss"), ([1.2, 1.4], [-.03, -.02], "loss"),
    ([.85, .95], [-.005, .005], "inconclusive"), ([.95, 1.2], [-.03, -.02], "inconclusive")])
def test_outcome_table(ratio, acc, expected):
    assert decide.outcome(ratio, acc) == expected


def simulate(speed=1.0, loss=0.0, n=20000, seed=0):
    r = np.random.default_rng(seed)
    arm, group = r.random(n) < .5, np.arange(n) // 8
    return r.lognormal(1, .2, n) * np.where(arm, speed, 1), r.random(n) < .97 - loss * arm, arm, group


@pytest.mark.parametrize("speed, loss, expected", [(.7, 0, "win"), (.7, .04, "trade-off"), (1, 0, "no difference"),
                                                   (1, .04, "loss"), (1.4, 0, "loss")])
def test_known_effects_are_found(monkeypatch, speed, loss, expected):
    monkeypatch.setattr(decide, "AB_BOOTSTRAP", 400)
    assert decide.ab_test(*simulate(speed, loss))["outcome"] == expected


def test_interval_covers_the_truth(monkeypatch):
    monkeypatch.setattr(decide, "AB_BOOTSTRAP", 200)
    hits = 0
    for s in range(60):
        r = decide.ab_test(*simulate(n=3000, seed=s))
        hits += r["latency_ratio_ci"][0] <= 1 <= r["latency_ratio_ci"][1]
    assert hits >= 55                       # 98.3% intervals: 59 of 60 expected


def test_sample_size_in_the_plan():
    assert 7700 < decide.needed_per_arm(.97) < 8100 and 12500 < decide.needed_per_arm(.95) < 13100
