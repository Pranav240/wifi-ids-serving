import importlib

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.config import MODELS

pytestmark = pytest.mark.skipif(not (MODELS / "CNN_int8.onnx").exists(), reason="models not exported yet")


def client(monkeypatch, metrics=None):
    monkeypatch.setenv("SERVE_MODELS", "CNN")
    monkeypatch.delenv("METRICS_ENABLED", raising=False)
    if metrics:
        monkeypatch.setenv("METRICS_ENABLED", metrics)
    from src import service
    return TestClient(importlib.reload(service).app)


def packets(c, blank=0.3):
    n, r = len(c.get("/v1/info").json()["features"]), np.random.default_rng(0)
    x = r.normal(size=(10, n)).astype(float).tolist()
    return [[None if r.random() < blank else v for v in p] for p in x]


@pytest.mark.parametrize("version", ["champion", "challenger"])
def test_answers_match_the_model_file(monkeypatch, version):
    c = client(monkeypatch)
    x = packets(c)
    r = c.post(f"/v1/predict/CNN/{version}", json={"packets": x})
    assert r.status_code == 200
    from src import preprocess, runtime
    p = preprocess.load(MODELS / "preprocess.json")
    file = MODELS / f"CNN_{'fp32' if version == 'champion' else 'int8'}.onnx"
    z = preprocess.apply(np.array(x, dtype=np.float32)[None], p)
    probs = runtime.probabilities(runtime.session(file), z)[0]
    assert r.json()["label"] == p["classes"][int(probs.argmax())]
    assert abs(r.json()["probability"] - probs.max()) < 1e-5


def test_bad_requests_are_refused(monkeypatch):
    c = client(monkeypatch)
    x = packets(c)
    assert c.post("/v1/predict/CNN/champion", json={"packets": x[:9]}).status_code == 422
    assert c.post("/v1/predict/CNN/champion", json={"packets": [p[:-1] for p in x]}).status_code == 422
    assert c.post("/v1/predict/CNN/champion", json={"packets": [["a"] * len(p) for p in x]}).status_code == 422
    assert c.post("/v1/predict/CNN/other", json={"packets": x}).status_code == 404
    assert c.post("/v1/predict/../x/champion", json={"packets": x}).status_code == 404


@pytest.mark.parametrize("value", [None, "0", "true"])
def test_metrics_are_off_unless_enabled(monkeypatch, value):
    assert client(monkeypatch, value).get("/metrics").status_code == 404


def test_metrics_labels_hold_no_data(monkeypatch):
    c = client(monkeypatch, "1")
    answer = c.post("/v1/predict/CNN/champion", json={"packets": packets(c)}).json()
    c.get("/some/secret-path")
    text = c.get("/metrics").text
    assert 'requests_total{route="/v1/predict/CNN/champion",status="200"} 1.0' in text
    assert 'route="other",status="404"' in text
    assert "secret-path" not in text and answer["label"] not in text
