"""Join the stored answers with the labels and apply the plan's rule. Writes each result once.

    python -m src.evaluate CNN
"""
import json
import sqlite3
import sys

import numpy as np
import pandas as pd

from src.config import DATA, MODELS, RESULTS
from src.decide import ab_test
from src.stream import DB, arms


def evaluate(model):
    out = RESULTS / f"ab_{model}.json"
    if out.exists():
        sys.exit(f"{out.name} exists. The plan allows one evaluation.")
    with sqlite3.connect(DB) as db:
        r = pd.read_sql("SELECT * FROM requests WHERE model=? ORDER BY seq", db, params=[model])
    d, classes = np.load(DATA / "model_input.npz"), json.load(open(MODELS / "preprocess.json"))["classes"]
    test = d["split"] == "test"
    n = int(test.sum())
    assert len(r) == n and sorted(r["window_id"]) == list(range(n)), "not every test window was answered exactly once"
    chal = (r["version"] == "challenger").to_numpy()
    assert np.array_equal(chal, arms(n)), "the traffic split differs from the one drawn before the run"
    ok = (r["status"] == 200).to_numpy()
    if (~ok).mean() > 0.001:
        sys.exit(f"{(~ok).sum()} requests failed: the plan says this run does not count")
    truth = np.array(classes)[d["y"][test]][r["window_id"]]
    correct, group = (r["predicted"] == truth).to_numpy(), d["group"][test][r["window_id"]]
    result = {"model": model, "traffic": "replayed test windows, no live users", "failed_requests": int((~ok).sum()),
              "seconds": round(float(r["at"].iloc[-1] - r["at"].iloc[0]), 1), **ab_test(r["latency_ms"], correct, chal, group)}
    from sklearn.metrics import f1_score
    for name, m in (("champion", ~chal), ("challenger", chal)):
        q = r[m]
        result[name] = {"windows": len(q), "accuracy": float(correct[m].mean()),
                        "macro_f1": float(f1_score(truth[m], q["predicted"].fillna(""), average="macro", labels=classes)),
                        "p50_ms": float(q["latency_ms"].median()), "p95_ms": float(q["latency_ms"].quantile(.95)),
                        "model_p50_ms": float(q["model_ms"].median()), "model_p95_ms": float(q["model_ms"].quantile(.95))}
    bins = np.arange(len(r)) * 40 // len(r)
    result["latency_over_time"] = [{"part": int(b), **{v: round(float(g.loc[g["version"] == v, "latency_ms"].median()), 4)
                                                       for v in ("champion", "challenger")}} for b, g in r.groupby(bins)]
    json.dump(result, open(out, "w"), indent=1)
    print(json.dumps({k: v for k, v in result.items() if k != "latency_over_time"}, indent=1))


if __name__ == "__main__":
    evaluate(sys.argv[1])
