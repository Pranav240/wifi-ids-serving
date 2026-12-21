"""Check the private Cloud Run service and save the result in results/cloud_check.json.

Needs CLOUD_URL and CLOUD_TOKEN (gcloud auth print-identity-token). Neither is saved.
The windows are made up, so no AWID3 data leaves the laptop.
"""
import json
import os
import sys
import time
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import httpx
import numpy as np

from src import preprocess, runtime
from src.config import MODELS, RESULTS

N = 100
url, auth = os.environ["CLOUD_URL"], {"Authorization": "Bearer " + os.environ["CLOUD_TOKEN"]}
params = preprocess.load(MODELS / "preprocess.json")
rng = np.random.default_rng(0)
f = len(params["features"])
X = rng.normal(size=(N, 10, f)) * 10.0 ** rng.integers(-1, 4, size=(N, 1, f))
X[rng.random(X.shape) < 0.3] = np.nan
bodies = [{"packets": [[None if np.isnan(v) else float(v) for v in p] for p in x]} for x in X]
Z = preprocess.apply(X.astype(np.float32), params)

out = {"date": date.today().isoformat(), "windows_per_version": N, "windows": "made up, not from AWID3"}
with httpx.Client(base_url=url, timeout=30) as c:
    path = "/v1/predict/CNN/champion"
    out["refused"] = {"no sign-in, health": c.get("/health").status_code,
                      "no sign-in, prediction": c.post(path, json=bodies[0]).status_code,
                      "wrong sign-in": c.post(path, json=bodies[0], headers={"Authorization": "Bearer wrong"}).status_code}
    t = time.perf_counter()
    c.get("/health", headers=auth).raise_for_status()
    out["first_signed_in_request_ms"] = round((time.perf_counter() - t) * 1000)
    out["metrics_status"] = c.get("/metrics", headers=auth).status_code
    out["bad_window_status"] = c.post(path, json={"packets": []}, headers=auth).status_code
    for version, kind in (("champion", "fp32"), ("challenger", "int8")):
        local = runtime.probabilities(runtime.session(MODELS / f"CNN_{kind}.onnx"), Z)
        ms, model_ms, same, diff, failed = [], [], 0, 0.0, 0
        for i, b in enumerate(bodies):
            t = time.perf_counter()
            r = c.post(f"/v1/predict/CNN/{version}", json=b, headers=auth)
            ms.append((time.perf_counter() - t) * 1000)
            if r.status_code != 200:
                failed += 1
                continue
            a = r.json()
            model_ms.append(a["model_ms"])
            same += a["label"] == params["classes"][int(local[i].argmax())]
            diff = max(diff, abs(a["probability"] - float(local[i].max())))
        out[version] = {"failed": failed, "same_class_as_local": same, "largest_probability_difference": round(diff, 6),
                        "p50_ms": round(float(np.percentile(ms, 50)), 1), "p95_ms": round(float(np.percentile(ms, 95)), 1),
                        "model_p50_ms": round(float(np.median(model_ms)), 3) if model_ms else None,
                        "classes_seen": len(set(local.argmax(1).tolist()))}
(RESULTS / "cloud_check.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
print(json.dumps(out, indent=1))
