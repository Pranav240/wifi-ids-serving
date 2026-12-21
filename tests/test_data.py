import json

import numpy as np
import pandas as pd
import pytest

from src import batch, leaks, preprocess
from src.config import DATA, RESULTS
from src.windows import window_key


def meta(rows):
    return pd.DataFrame([dict(zip(("key", "label", "split", "capture", "session", "block"), r)) for r in rows])


def test_each_distinct_window_once_and_training_wins(monkeypatch):
    monkeypatch.setattr(batch, "MIN_CLASS_TOTAL", 1)
    monkeypatch.setattr(batch, "MIN_CLASS_TEST", 0)
    m = meta([(b"a", "X", "test", "c", "s", 0), (b"a", "Y", "train", "c", "s", 1), (b"a", "Y", "val", "c", "s", 2),
              (b"b", "X", "test", "c", "s", 0), (b"b", "X", "test", "c", "s", 0), (b"c", "Z", "val", "c", "s", 2)])
    chosen, counts, dropped, shared = batch.choose(m)
    got = {k: (l, s) for k, l, s in zip(chosen["key"], chosen["label"], chosen["split"])}
    assert got == {b"a": ("Y", "train"), b"b": ("X", "test"), b"c": ("Z", "val")}
    assert set(shared["key"]) == {b"a"} and dropped == []


def test_small_classes_go_and_big_ones_are_capped(monkeypatch):
    monkeypatch.setitem(batch.CAPS, "train", 50)
    rows = [(f"{i}".encode(), "big", ["train", "test"][i % 2], "c", "s", i) for i in range(400)]
    rows += [(f"s{i}".encode(), "small", "test", "c", "s", i) for i in range(199)]
    chosen, _, dropped, _ = batch.choose(meta(rows))
    assert dropped == ["small"]
    assert chosen["split"].value_counts().to_dict() == {"test": 200, "train": 50}


def example(seed=0):
    r = np.random.default_rng(seed)
    X = r.normal(size=(60, 10, 3)).astype(np.float32)
    X[r.random(X.shape) < .3] = np.nan
    split = np.array(["train"] * 40 + ["val"] * 10 + ["test"] * 10)
    y, group = np.array(["a", "b"] * 30), np.arange(60).astype(str)
    p = preprocess.fit(X[split == "train"], "fgh", ["a", "b"])
    return X, y, split, group, p


def test_clean_example_passes():
    X, y, split, group, p = example()
    assert leaks.check(X, preprocess.apply(X, p), y, split, group, "fgh", p)["test"] == 10


def test_a_copied_test_window_is_caught():
    X, y, split, group, p = example()
    X[55] = X[3]
    with pytest.raises(AssertionError, match="copies of training"):
        leaks.check(X, preprocess.apply(X, p), y, split, group, "fgh", p)
    assert leaks.copies_of_training(X, split).nonzero()[0].tolist() == [55]


def test_a_copy_made_by_filling_blanks_is_caught():
    X, y, split, group, p = example()
    X[3], X[55] = 1.0, 1.0
    X[3, 0, 0] = np.nan
    X[55, 0, 0] = np.float32(p["fill"][0])
    p = preprocess.fit(X[split == "train"], "fgh", ["a", "b"])
    X[55, 0, 0] = np.float32(p["fill"][0])
    assert window_key(X[3]) != window_key(X[55])
    assert leaks.copies_of_training(preprocess.apply(X, p), split)[55]


def test_a_split_block_and_leaky_scaling_are_caught():
    X, y, split, group, p = example()
    with pytest.raises(AssertionError, match="two splits"):
        leaks.check(X, preprocess.apply(X, p), y, split, np.where(group == "55", "3", group), "fgh", p)
    bad = preprocess.fit(X, "fgh", ["a", "b"])
    with pytest.raises(AssertionError, match="outside training"):
        leaks.check(X, preprocess.apply(X, bad), y, split, group, "fgh", bad)


@pytest.mark.skipif(not (DATA / "model_input.npz").exists(), reason="needs the real split (not in CI)")
def test_real_split_has_no_copy_of_a_training_window():
    d = np.load(DATA / "model_input.npz")
    params = preprocess.load(DATA.parent / "models" / "preprocess.json")
    names = np.array(params["classes"])[d["y"]]
    out = leaks.check(d["X"], d["Z"], names, d["split"], d["group"], params["features"], params)
    saved = json.load(open(RESULTS / "leak_checks.json"))
    assert all(out[k] == saved[k] for k in out)
