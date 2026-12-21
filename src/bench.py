"""Speed, memory and accuracy of every version (PLAN.md section 3). Each measurement runs in a fresh process.

    python -m src.bench
"""
import json
import os
import pickle
import subprocess
import sys
import time

import numpy as np
import psutil

from src.config import (BENCH_BATCH, BENCH_REPEATS, BENCH_WARMUP, BENCH_WINDOWS, DATA, MODELS, NETS, RESULTS, ROOT, SEED,
                        TREES)

VERSIONS = [(m, k) for m in NETS for k in ("original", "onnx", "int8")] + [(m, k) for m in TREES for k in ("original", "onnx")]
TEST_NOISE_SEED = 123


def predictor(name, kind):
    """A function from scaled windows to class probabilities, on one thread."""
    if kind in ("onnx", "int8"):
        from src.runtime import probabilities, session
        path = MODELS / f"{name}_{'fp32' if kind == 'onnx' else 'int8'}.onnx" if name in NETS else MODELS / "native" / f"{name}.onnx"
        s = session(path)
        return lambda x: probabilities(s, x)
    if name in NETS:
        os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
        import tensorflow as tf
        tf.config.threading.set_intra_op_parallelism_threads(1)
        tf.config.threading.set_inter_op_parallelism_threads(1)
        net = tf.keras.models.load_model(MODELS / "native" / f"{name}.keras", compile=False)
        fast = tf.function(lambda x: net(x, training=False), reduce_retracing=True)
        return lambda x: fast(tf.constant(x)).numpy()
    import warnings
    warnings.simplefilter("ignore", UserWarning)
    model = pickle.load(open(MODELS / "native" / f"{name}.pkl", "rb"))
    if name != "DecisionTree":
        model.set_params(n_jobs=1)
    return model.predict_proba


def worker(name, kind, repeat, out):
    from src.paper_code.noise import apply_test_noise
    d = np.load(DATA / "model_input.npz")
    Z, y = d["Z"][d["split"] == "test"], d["y"][d["split"] == "test"]
    rng = np.random.default_rng([SEED, repeat])                 # the same windows for every version
    pick = rng.choice(len(Z), BENCH_WARMUP + BENCH_WINDOWS, replace=False)
    shape = (lambda x: x) if name in NETS else (lambda x: x.reshape(len(x), -1))
    predict = predictor(name, kind)
    ms = []
    for i in pick:
        x = shape(Z[i:i + 1])
        t = time.perf_counter()
        predict(x)
        ms.append((time.perf_counter() - t) * 1000)
    ms = np.array(ms[BENCH_WARMUP:])
    batches = [shape(Z[pick[i:i + BENCH_BATCH]]) for i in range(0, BENCH_WINDOWS, BENCH_BATCH)]
    predict(batches[0])
    t = time.perf_counter()
    for x in batches:
        predict(x)
    rate = sum(map(len, batches)) / (time.perf_counter() - t)
    row = {"p50_ms": float(np.median(ms)), "p95_ms": float(np.quantile(ms, .95)), "windows_per_s": rate,
           "peak_memory_mb": psutil.Process().memory_info().peak_wset / 1e6}
    if repeat == 0:
        from sklearn.metrics import accuracy_score, f1_score
        train = d["Z"][d["split"] == "train"].reshape(-1, Z.shape[2]).std(axis=0)
        noisy = apply_test_noise(Z, np.where(train == 0, 1.0, train), np.random.RandomState(TEST_NOISE_SEED))
        for cond, X in (("clean", Z), ("noisy", noisy)):
            p = np.concatenate([predict(shape(X[i:i + 256])) for i in range(0, len(X), 256)]).argmax(1)
            row[f"accuracy_{cond}"] = float(accuracy_score(y, p))
            row[f"macro_f1_{cond}"] = float(f1_score(y, p, average="macro"))
            far = ~np.load(DATA / "near.npy")                    # DEVIATIONS.md, A1
            row[f"accuracy_{cond}_without_near_copies"] = float(accuracy_score(y[far], p[far]))
    json.dump(row, open(out, "w"))


def main():
    rng, rows, tmp = np.random.default_rng(SEED), {v: [] for v in VERSIONS}, DATA / "bench"
    tmp.mkdir(exist_ok=True)
    for r in range(BENCH_REPEATS):
        for i in rng.permutation(len(VERSIONS)):
            name, kind = VERSIONS[i]
            out = tmp / f"{name}_{kind}_{r}.json"
            subprocess.run([sys.executable, "-m", "src.bench", "worker", name, kind, str(r), str(out)], cwd=ROOT, check=True)
            rows[name, kind].append(json.load(open(out)))
        print("repeat", r + 1, "done", flush=True)
    table = []
    for (name, kind), rs in rows.items():
        line = {"model": name, "version": kind}
        for k in ("p50_ms", "p95_ms", "windows_per_s", "peak_memory_mb"):
            v = [x[k] for x in rs]
            line[k], line[k + "_sd"] = round(float(np.mean(v)), 4), round(float(np.std(v, ddof=1)), 4)
        table.append({**line, **{k: round(v, 5) for k, v in rs[0].items() if k.startswith(("accuracy", "macro"))}})
    json.dump({"repeats": BENCH_REPEATS, "windows_per_repeat": BENCH_WINDOWS, "threads": 1, "batch": BENCH_BATCH,
               "cpu": "Intel Core i5-1135G7", "rows": table}, open(RESULTS / "speed.json", "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1:2] == ["worker"]:
        worker(sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5])
    else:
        main()
