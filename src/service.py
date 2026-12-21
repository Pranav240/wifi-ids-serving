"""The model service: one process that serves the normal and the INT8 version side by side.

    uvicorn src.service:app --port 8000

SERVE_MODELS     which networks to load, for example "CNN,LSTM" (default: CNN)
METRICS_ENABLED  "1" adds GET /metrics for Prometheus (default: off)
"""
import os
import time

import numpy as np
from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel, field_validator

from src import preprocess
from src.config import MODELS, WINDOW
from src.runtime import probabilities, session

VERSIONS = {"champion": "fp32", "challenger": "int8"}
PARAMS = preprocess.load(MODELS / "preprocess.json")
N_FEATURES = len(PARAMS["features"])
SESSIONS = {(m, v): session(MODELS / f"{m}_{kind}.onnx")
            for m in os.environ.get("SERVE_MODELS", "CNN").split(",") for v, kind in VERSIONS.items()}

app = FastAPI(title="Wi-Fi IDS model service", docs_url=None, redoc_url=None)


class Window(BaseModel):
    """10 packets in order, each with the features listed by GET /v1/info. null means blank."""
    packets: list[list[float | None]]

    @field_validator("packets")
    @classmethod
    def shape(cls, v):
        if len(v) != WINDOW or any(len(p) != N_FEATURES for p in v):
            raise ValueError(f"expected {WINDOW} packets of {N_FEATURES} values")
        return v


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/v1/info")
async def info():
    return {"features": PARAMS["features"], "classes": PARAMS["classes"], "window": WINDOW,
            "loaded": [f"{m}/{v}" for m, v in SESSIONS]}


@app.post("/v1/predict/{model}/{version}")
async def predict(model: str, version: str, window: Window):
    sess = SESSIONS.get((model, version))
    if sess is None:
        raise HTTPException(404, "unknown model or version")
    x = np.array(window.packets, dtype=np.float32)[None]          # null becomes NaN
    z = preprocess.apply(x, PARAMS)
    t = time.perf_counter()
    p = probabilities(sess, z)[0]
    ms = (time.perf_counter() - t) * 1000
    k = int(p.argmax())
    return {"label": PARAMS["classes"][k], "probability": round(float(p[k]), 6), "model_ms": round(ms, 4)}


if os.environ.get("METRICS_ENABLED") == "1":
    from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest

    REGISTRY = CollectorRegistry()
    REQUESTS = Counter("requests_total", "Requests by route and status", ["route", "status"], registry=REGISTRY)
    LATENCY = Histogram("request_seconds", "Time inside the service by route", ["route"], registry=REGISTRY,
                        buckets=(.0002, .0005, .001, .002, .003, .005, .01, .025, .05, .1, .5))
    KNOWN = {f"/v1/predict/{m}/{v}" for m, v in SESSIONS} | {"/health", "/v1/info"}

    @app.middleware("http")
    async def measure(request: Request, call_next):
        # only fixed route names become labels: never window values, predictions or free text
        route = request.url.path if request.url.path in KNOWN else "other"
        t, status = time.perf_counter(), "500"
        try:
            response = await call_next(request)
            status = str(response.status_code)
            return response
        finally:
            if request.url.path != "/metrics":
                REQUESTS.labels(route, status).inc()
                LATENCY.labels(route).observe(time.perf_counter() - t)

    @app.get("/metrics")
    async def metrics():
        return Response(generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)
