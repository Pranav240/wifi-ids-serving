"""The checks of PLAN.md section 1. Training stops if one fails."""
import numpy as np

from src import preprocess
from src.windows import window_key


def keys(X):
    return np.array([window_key(x) for x in X])


def copies_of_training(X, split):
    """True for every validation or test window whose exact values occur in training."""
    k = keys(X)
    return (split != "train") & np.isin(k, k[split == "train"])


def check(X_raw, X_model, y, split, group, features, params):
    for name, X in (("raw", X_raw), ("model input", X_model)):
        k = keys(X)
        for part in ("val", "test"):
            n = np.isin(k[split == part], k[split == "train"]).sum()
            assert n == 0, f"{n} {part} windows are copies of training windows ({name})"
    first = {}
    for g, s in zip(group, split):
        assert first.setdefault(g, s) == s, f"block {g} is in two splits"
    junk = np.where((split == "train")[:, None, None], X_raw, 12345.0)
    again = preprocess.fit(junk[split == "train"], features, params["classes"])
    assert again == params, "fill or scaling depends on rows outside training"
    assert set(y[split != "train"]) <= set(y[split == "train"]), "a class is missing from training"
    return {"train": int((split == "train").sum()), "val": int((split == "val").sum()),
            "test": int((split == "test").sum()), "copies_of_training_in_val_or_test": 0, "blocks_in_two_splits": 0}
