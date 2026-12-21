"""Do the INT8 files give the same answers on a processor without VNNI instructions?

Added after the deployment: Cloud Run's INT8 answers differed from the laptop's. The same container image is run here
with an emulated Haswell processor (QEMU), on 3,000 random test windows, one at a time as in the service. It also checks
on the laptop whether the answers depend on how many windows are sent together. Nothing is sent anywhere, no model is changed.
Saves results/int8_cpu.json.

    python ops/check_cpu.py          needs Docker, the image wifi-ids-service and data/
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NETS = ("CNN", "LSTM", "Transformer")
N, EMULATED = 10_000, 3_000
INSIDE = '''
import sys, pathlib, numpy as np
sys.path.insert(0, "/app")
from src import runtime
s = runtime.session(pathlib.Path("/m") / (sys.argv[1] + "_int8.onnx"))
Z = np.load("/t/z.npy")
np.save("/t/emulated_" + sys.argv[1] + ".npy", np.concatenate([runtime.probabilities(s, Z[i:i + 1]) for i in range(len(Z))]))
'''


def main():
    sys.path.insert(0, str(ROOT))
    import numpy as np
    from sklearn.metrics import f1_score

    from src import preprocess, runtime
    from src.config import DATA, MODELS, RESULTS

    d, params = np.load(DATA / "model_input.npz"), preprocess.load(MODELS / "preprocess.json")
    test = np.flatnonzero(d["split"] == "test")
    pick = np.random.default_rng(42).choice(test, N, replace=False)
    Z, y = preprocess.apply(d["X"][pick], params), d["y"][pick]
    if y.dtype.kind in "US":
        y = np.array([params["classes"].index(v) for v in y])
    out = {"windows_emulated": EMULATED, "windows_batch_check": N, "processor": "emulated Haswell (AVX2, no VNNI)", "models": {}}
    with tempfile.TemporaryDirectory() as t:
        np.save(Path(t) / "z.npy", Z[:EMULATED])
        (Path(t) / "run.py").write_text(INSIDE)
        jobs = " ".join(f"(qemu-x86_64 -cpu Haswell $(command -v python) /t/run.py {m} 2>&1 | grep -iE 'error|killed') &" for m in NETS)
        subprocess.run(["docker", "run", "--rm", "--user", "root", "--memory", "3g", "-v", f"{t}:/t", "-v", f"{MODELS}:/m:ro",
                        "--entrypoint", "sh", "wifi-ids-service", "-c",
                        f"apt-get update -qq >/dev/null 2>&1; apt-get install -y -qq qemu-user >/dev/null 2>&1; {jobs} wait"],
                       check=True, timeout=540)
        for m in NETS:
            def run(kind, size, n):
                sess = runtime.session(MODELS / f"{m}_{kind}.onnx")
                return np.concatenate([runtime.probabilities(sess, Z[i:i + size]) for i in range(0, n, size)])

            def score(p):
                k, t = p.argmax(1), y[:len(p)]
                return {"accuracy": float((k == t).mean()), "macro_f1": float(f1_score(t, k, average="macro"))}

            here, there = run("int8", 1, EMULATED), np.load(Path(t) / f"emulated_{m}.npy")
            out["models"][m] = {
                "one_at_a_time": {"float32_laptop": score(run("fp32", 1, EMULATED)), "int8_laptop": score(here), "int8_no_vnni": score(there),
                                  "different_class": int((here.argmax(1) != there.argmax(1)).sum()),
                                  "largest_probability_difference": float(abs(here - there).max())},
                "laptop_accuracy_by_batch_size": {kind: {str(b): score(run(kind, b, N))["accuracy"] for b in (1, 64, 1000, N)}
                                                  for kind in ("fp32", "int8")}}
    (RESULTS / "int8_cpu.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
