"""Send training windows to the service for a while, only to have something to look at in Grafana.

    python ops/load.py 60          seconds
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import httpx

from src.stream import SERVICE, body, windows

X, end, n = windows("train"), time.time() + float(sys.argv[1]), 0
with httpx.Client(base_url=SERVICE, timeout=5) as c:
    while time.time() < end:
        r = c.post(f"/v1/predict/CNN/{('champion', 'challenger')[n % 2]}", content=body(X[n % len(X)]),
                   headers={"content-type": "application/json"})
        r.raise_for_status()
        n += 1
print(n, "requests")
