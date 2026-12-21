"""The web dashboard. Reads the live database while a replay runs and the committed results otherwise.

    uvicorn src.dashboard:app --port 8092
"""
import json
import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.config import NETS, ROOT

RESULTS = Path(os.environ.get("RESULTS_DIR", ROOT / "results"))
DB = Path(os.environ.get("STREAM_DB", ROOT / "data" / "stream.db"))
WEB = ROOT / "web"

app = FastAPI(title="A/B test dashboard", docs_url=None, redoc_url=None)


def read(name):
    path = RESULTS / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


@app.get("/api/status")
def status():
    """running: answers arrived in the last 10 seconds. finished: a result file exists. Otherwise: no data."""
    total = (read("leak_checks.json") or {}).get("test")
    if DB.exists():
        with closing(sqlite3.connect(f"file:{DB.as_posix()}?mode=ro", uri=True)) as db:
            row = db.execute("SELECT model, COUNT(*), MAX(at) FROM requests GROUP BY model ORDER BY MAX(at) DESC").fetchone()
        if row and time.time() - row[2] < 10:
            return {"state": "running", "model": row[0], "answered": row[1], "total": total}
    done = [r for r in (read(f"ab_{m}.json") for m in NETS) if r]
    if done:
        return {"state": "finished", "runs": len(done), "answered": sum(r["champion"]["windows"] + r["challenger"]["windows"]
                                                                       for r in done)}
    return {"state": "no data"}


@app.get("/api/results/{model}")
def results(model: str):
    if model not in NETS:
        raise HTTPException(404, "unknown model")
    r = read(f"ab_{model}.json")
    if r is None:
        raise HTTPException(404, "no result yet")
    return r


@app.get("/")
def page():
    return FileResponse(WEB / "index.html")


app.mount("/static", StaticFiles(directory=WEB), name="static")
