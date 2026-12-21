"""Replay test windows through the broker and split them between the two versions.

    python -m src.stream produce CNN     put every test window on the topic, in random order, without its label
    python -m src.stream route CNN       read the topic; send each window to champion or challenger; store the answers

The arm of every window is drawn before the run. The router never sees a label.
"""
import json
import os
import sqlite3
import sys
import time

import numpy as np

from src.config import AB_WARMUP, DATA, SEED

BROKER = os.environ.get("KAFKA_BROKER", "127.0.0.1:19092")
SERVICE = os.environ.get("SERVICE_URL", "http://127.0.0.1:8000")
DB = DATA / "stream.db"
SCHEMA = """CREATE TABLE IF NOT EXISTS requests (model TEXT, seq INTEGER, window_id INTEGER, version TEXT, latency_ms REAL,
            model_ms REAL, predicted TEXT, status INTEGER, at REAL, PRIMARY KEY (model, seq))"""


def replay_order(n):
    return np.random.default_rng(SEED).permutation(n)


def arms(n):
    """True: challenger. One fair coin per position in the stream."""
    return np.random.default_rng([SEED, 1]).random(n) < 0.5


def body(x):
    return json.dumps({"packets": [[None if v != v else v for v in p] for p in x.tolist()]})


def windows(part):
    d = np.load(DATA / "model_input.npz")
    return d["X"][d["split"] == part]


def produce(model):
    from confluent_kafka import Producer
    from confluent_kafka.admin import AdminClient, NewTopic
    topic, X = f"windows-{model}", windows("test")
    admin = AdminClient({"bootstrap.servers": BROKER})
    for f in admin.create_topics([NewTopic(topic, 1, 1)]).values():
        f.result()                                    # fails if the topic exists: a replay is never mixed with another
    p = Producer({"bootstrap.servers": BROKER, "enable.idempotence": True, "linger.ms": 20})
    failed = []
    for seq, i in enumerate(replay_order(len(X))):
        while True:
            try:
                p.produce(topic, key=f"{seq}|{i}", value=body(X[i]), on_delivery=lambda e, m: e and failed.append(e))
                break
            except BufferError:
                p.poll(0.5)
        p.poll(0)
    p.flush(60)
    assert not failed, failed[:3]
    print(f"{topic}: {len(X)} windows")


def route(model):
    import httpx
    from confluent_kafka import Consumer
    db = sqlite3.connect(DB)
    db.execute(SCHEMA)
    db.execute("PRAGMA journal_mode=WAL")
    if db.execute("SELECT COUNT(*) FROM requests WHERE model=?", [model]).fetchone()[0]:
        sys.exit(f"{model} already has a run. The plan allows one.")
    n = int((np.load(DATA / "model_input.npz")["split"] == "test").sum())
    challenger, train = arms(n), windows("train")
    warm = np.random.default_rng([SEED, 2]).choice(len(train), AB_WARMUP, replace=False)
    head = {"content-type": "application/json"}
    consumer = Consumer({"bootstrap.servers": BROKER, "group.id": f"router-{model}", "auto.offset.reset": "earliest",
                         "enable.auto.commit": False})
    consumer.subscribe([f"windows-{model}"])
    with httpx.Client(base_url=SERVICE, timeout=5) as client:
        for k, i in enumerate(warm):                  # both versions, not stored
            client.post(f"/v1/predict/{model}/{('champion', 'challenger')[k % 2]}", content=body(train[i]), headers=head)
        seq, idle = 0, time.time()
        while seq < n:
            m = consumer.poll(1.0)
            if m is None:
                assert time.time() - idle < 60, f"no message for 60 s after {seq}"
                continue
            assert not m.error(), m.error()
            idle, (at, window_id) = time.time(), map(int, m.key().decode().split("|"))
            assert at == seq, "messages out of order"
            version = "challenger" if challenger[seq] else "champion"
            t = time.perf_counter()
            try:
                r = client.post(f"/v1/predict/{model}/{version}", content=m.value(), headers=head)
                ms, status = (time.perf_counter() - t) * 1000, r.status_code
                a = r.json() if status == 200 else {}
            except httpx.HTTPError:
                ms, status, a = (time.perf_counter() - t) * 1000, 0, {}
            db.execute("INSERT INTO requests VALUES (?,?,?,?,?,?,?,?,?)",
                       [model, seq, window_id, version, ms, a.get("model_ms"), a.get("label"), status, time.time()])
            seq += 1
            if seq % 500 == 0:
                db.commit()
        db.commit()
    consumer.close()
    print(f"{model}: {n} windows answered")


if __name__ == "__main__":
    {"produce": produce, "route": route}[sys.argv[1]](sys.argv[2])
