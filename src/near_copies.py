"""Not in the plan (see DEVIATIONS.md): how strict is "no exact copy" when one feature is a packet counter?
Counts test windows that equal a training window once wlan.seq and the signal strength are ignored.

    python -m src.near_copies
"""
import json

import numpy as np

from src.config import DATA, RESULTS
from src.leaks import keys

IGNORED = ["wlan.seq", "radiotap.dbm_antsignal"]


def near_copies(d, features):
    keep = [i for i, f in enumerate(features) if f not in IGNORED]
    k, split = keys(d["X"][:, :, keep]), d["split"]
    return np.isin(k[split == "test"], k[split == "train"])


def main():
    d = np.load(DATA / "model_input.npz")
    params = json.load(open(RESULTS.parent / "models" / "preprocess.json"))
    near, y = near_copies(d, params["features"]), d["y"][d["split"] == "test"]
    out = {"ignored_features": IGNORED, "test_windows": len(near), "near_copies": int(near.sum()),
           "share": round(float(near.mean()), 4),
           "share_per_class": {c: round(float(near[y == i].mean()), 4) for i, c in enumerate(params["classes"])}}
    json.dump(out, open(RESULTS / "near_copies.json", "w"), indent=1)
    np.save(DATA / "near.npy", near)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
