"""Phase 2: all AWID3 packets to windows, with Dask. Steps, each logged to results/batch_log.json:

  ids       read sender, time order and label of every packet
  assign    give every 10-packet window a session, a block and a split (no feature values used)
  features  choose the features again, from packets of training windows only
  values    read those features for every packet
  windows   write the windows to Parquet, one file per capture
  dedupe    keep one copy of each distinct window, cap classes, write the final split

    python -m src.batch            all steps
    python -m src.batch values     from one step on
"""
import json
import re
import shutil
import sys
import time

import numpy as np
import pandas as pd
import psutil
import pyarrow as pa
import pyarrow.parquet as pq
from dask.distributed import Client, LocalCluster, as_completed

from src.config import (CAPS, DATA, FEATURE_FILES_PER_CAPTURE, FEATURE_ROWS, MIN_CLASS_TEST,
                        MIN_CLASS_TOTAL, RAW_DIR, RESULTS, SEED, WINDOW)
from src.windows import SESSION_COLS, assign, session_of, split_of, to_float32, window_key

STEPS = ["ids", "assign", "features", "values", "windows", "dedupe"]


def capture_of(path):
    return re.sub(r"^\d+\.", "", path.parent.name)


def raw_files():
    number = lambda p: int(re.search(r"(\d+)\.csv$", p.name).group(1))
    folders = sorted((d for d in RAW_DIR.iterdir() if d.is_dir()), key=lambda d: int(d.name.split(".")[0]))
    return [f for d in folders for f in sorted(d.glob("*.csv"), key=number)]


def labels_of(raw, capture):
    """Normal, or the folder's name: the raw spelling of one attack varies (Kr00k / Kr00K)."""
    return np.where(raw.astype(str).str.strip().str.lower() == "normal", "Normal", capture)


def write_atomic(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def read_ids(path, out):
    cols = ["frame.number", "Label"] + SESSION_COLS
    df = pd.read_csv(path, usecols=cols, dtype=str, encoding_errors="replace")
    n_raw = len(df)
    df["frame_number"] = pd.to_numeric(df["frame.number"], errors="coerce")
    df = df[df["Label"].notna() & df["frame_number"].notna()]
    write_atomic(pd.DataFrame({"frame_number": df["frame_number"].astype("int64"),
                               "session": pd.Categorical(session_of(df)),
                               "label": pd.Categorical(labels_of(df["Label"], capture_of(path)))}), out)
    return n_raw, len(df)


def read_values(path, out, features):
    have = pd.read_csv(path, nrows=0).columns
    cols = ["frame.number", "Label"] + [f for f in features if f in have]
    df = pd.read_csv(path, usecols=cols, dtype=str, encoding_errors="replace")
    df["frame_number"] = pd.to_numeric(df["frame.number"], errors="coerce")
    df = df[df["Label"].notna() & df["frame_number"].notna()]
    write_atomic(pd.DataFrame({"frame_number": df["frame_number"].astype("int64"),
                               **{f: to_float32(df[f] if f in df else [None] * len(df)) for f in features}}), out)
    return len(df), len(df)


def read_training_rows(path, frames):
    df = pd.read_csv(path, low_memory=False, encoding_errors="replace")
    return df[pd.to_numeric(df["frame.number"], errors="coerce").isin(frames)].assign(
        Label=lambda d: labels_of(d["Label"], capture_of(path)))


def over_files(client, fn, files, kind, *args):
    """One Dask task per file. Files already done are skipped, so a stopped run resumes."""
    outs = {f: DATA / kind / capture_of(f) / f"{i:04d}.parquet" for i, f in enumerate(files)}
    todo = [f for f in files if not outs[f].exists()]
    raw = kept = 0
    for k, fut in enumerate(as_completed([client.submit(fn, f, outs[f], *args, pure=False) for f in todo]), 1):
        a, b = fut.result()
        raw, kept = raw + a, kept + b
        if k % 100 == 0:
            print(f"  {k}/{len(todo)} files", flush=True)
    return {"files": len(files), "files_read_now": len(todo), "rows_read_now": raw, "rows_kept_now": kept}


def captures(files):
    return list(dict.fromkeys(capture_of(f) for f in files))


def step_ids(client, files):
    return over_files(client, read_ids, files, "ids")


def load_ids(capture):
    parts = sorted((DATA / "ids" / capture).glob("*.parquet"))
    df = pd.concat([pd.read_parquet(p).astype({"session": str, "label": str}).assign(file=int(p.stem))
                    for p in parts], ignore_index=True)
    assert df["frame_number"].is_unique, capture
    return df


def step_assign(client, files):
    rows = n = 0
    for c in captures(files):
        ids = load_ids(c)
        order, info = assign(ids)
        blocks = info[["session", "block"]].drop_duplicates()
        blocks["split"] = [split_of(c, s, b) for s, b in zip(blocks["session"], blocks["block"])]
        info = info.merge(blocks, on=["session", "block"], how="left")
        lab = pd.Categorical(ids["label"].to_numpy()[order])
        w = lab.codes.reshape(-1, WINDOW)          # labels are sorted, so ties go to the first name
        votes = np.stack([(w == k).sum(1) for k in range(len(lab.categories))])
        info["label"] = np.asarray(lab.categories)[votes.argmax(0)]
        info["mixed"] = votes.max(0) < WINDOW
        info["first_frame"] = ids["frame_number"].to_numpy()[order].reshape(-1, WINDOW)[:, 0]
        write_atomic(info, DATA / "assign" / f"{c}.parquet")
        np.save(DATA / "assign" / f"{c}_order.npy", order.astype(np.int64))
        rows, n = rows + len(ids), n + len(info)
        print(f"  {c}: {len(ids):,} packets, {len(info):,} windows", flush=True)
    return {"packets": rows, "windows": n, "packets_left_over": rows - n * WINDOW}


def step_features(client, files):
    from src.paper_code import select_features as sf
    by_index, jobs, rng = dict(enumerate(files)), [], np.random.default_rng(SEED)
    for c in captures(files):
        ids = load_ids(c)
        order = np.load(DATA / "assign" / f"{c}_order.npy")
        split = pd.read_parquet(DATA / "assign" / f"{c}.parquet", columns=["split"])["split"].to_numpy()
        train = ids.iloc[order[np.repeat(split == "train", WINDOW)]]
        attack = train[train["label"] != "Normal"]
        pool = np.sort(attack["file"].unique())
        pick = rng.choice(pool, min(FEATURE_FILES_PER_CAPTURE, len(pool)), replace=False)
        chosen = []
        for part in (attack, train[train["label"] == "Normal"]):
            part = part[part["file"].isin(pick)]
            chosen.append(part.iloc[rng.choice(len(part), min(FEATURE_ROWS, len(part)), replace=False)])
        for f, g in pd.concat(chosen).groupby("file"):
            jobs.append(client.submit(read_training_rows, by_index[f], set(g["frame_number"].tolist()), pure=False))
    pooled = pd.concat([j.result() for j in jobs], ignore_index=True)
    pooled, numeric = sf.coerce_numeric_features(pooled)
    kept = sf.filter_missing_and_variance(pooled, numeric)
    importance = sf.rank_by_importance(pooled, kept, "Label")
    unique = sf.prune_correlated(pooled, [f for f in importance.index if f in kept])
    features, ranked = sf.select_by_cumulative_importance(importance, unique)
    json.dump({"features": features, "importance": {k: round(float(v), 5) for k, v in ranked.items()},
               "rows_used": len(pooled), "rows_from": "training windows only", "files_read": len(jobs)},
              open(RESULTS / "features.json", "w"), indent=2)
    return {"rows_used": len(pooled), "features": len(features)}


def features():
    return json.load(open(RESULTS / "features.json"))["features"]


def step_values(client, files):
    return over_files(client, read_values, files, "values", features())


def step_windows(client, files):
    total, F = 0, features()
    for c in captures(files):
        out = DATA / "windows" / f"{c}.parquet"
        info = pd.read_parquet(DATA / "assign" / f"{c}.parquet")
        total += len(info)
        if out.exists():
            continue
        order = np.load(DATA / "assign" / f"{c}_order.npy")
        ids = np.concatenate([pq.read_table(p, columns=["frame_number"])["frame_number"].to_numpy()
                              for p in sorted((DATA / "ids" / c).glob("*.parquet"))])
        parts = sorted((DATA / "values" / c).glob("*.parquet"))
        frames = np.concatenate([pq.read_table(p, columns=["frame_number"])["frame_number"].to_numpy() for p in parts])
        assert np.array_equal(ids, frames), f"{c}: the two passes read different packets"
        X = np.empty((len(info), WINDOW, len(F)), np.float32)
        for j, f in enumerate(F):                  # one column at a time keeps memory low
            col = np.concatenate([pq.read_table(p, columns=[f])[f].to_numpy() for p in parts])
            X[:, :, j] = col[order].reshape(-1, WINDOW)
        table = pa.Table.from_pandas(info.assign(
            capture=c, session=[re.sub(r"\W", "", split_key(s)) for s in info["session"]],
            key=[window_key(x) for x in X]), preserve_index=False)
        table = table.append_column("x", pa.FixedSizeListArray.from_arrays(pa.array(X.reshape(-1)), WINDOW * len(F)))
        out.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, out.with_suffix(".tmp"), row_group_size=50_000)
        out.with_suffix(".tmp").replace(out)
        print(f"  {c}: {len(info):,} windows written", flush=True)
    return {"windows": total, "parquet_mb": round(sum(p.stat().st_size for p in (DATA / "windows").glob("*.parquet")) / 1e6)}


def split_key(session):
    """A short code instead of the MAC address, so no address leaves this step."""
    import hashlib
    return hashlib.blake2b(f"{SEED}|{session}".encode(), digest_size=6).hexdigest()


def choose(meta, seed=SEED):
    """One row per distinct window. A window seen in several splits belongs to the first of
    train, val, test. Its label is the most common one. Then small classes go and big ones are capped."""
    rank = {"train": 0, "val": 1, "test": 2}
    meta = meta.assign(rank=meta["split"].map(rank), row=np.arange(len(meta)))
    votes = meta.groupby(["key", "label"], sort=True).size().rename("n").reset_index()
    top = votes.sort_values(["key", "n", "label"], ascending=[True, False, True]).drop_duplicates("key")
    shared = votes[votes.duplicated("key", keep=False)]
    first = meta.sort_values(["rank", "row"]).drop_duplicates("key").drop(columns="label")
    one = first.merge(top[["key", "label"]], on="key").sort_values("row")
    counts = one.groupby(["label", "split"]).size().unstack(fill_value=0).reindex(columns=list(rank), fill_value=0)
    ok = counts.index[(counts.sum(axis=1) >= MIN_CLASS_TOTAL) & (counts["test"] >= MIN_CLASS_TEST)]
    rng, keep = np.random.default_rng(seed), []
    for (label, split), g in one[one["label"].isin(ok)].groupby(["label", "split"]):
        keep.append(g if len(g) <= CAPS[split] else g.iloc[np.sort(rng.choice(len(g), CAPS[split], replace=False))])
    return pd.concat(keep).sort_values("row"), counts, sorted(set(counts.index) - set(ok)), shared


def step_dedupe(client, files):
    names, metas = captures(files), []
    for c in names:
        t = pq.read_table(DATA / "windows" / f"{c}.parquet",
                          columns=["capture", "session", "block", "window", "first_frame", "split", "label", "key"])
        metas.append(t.to_pandas().assign(at=np.arange(t.num_rows)))
    meta = pd.concat(metas, ignore_index=True)
    chosen, counts, dropped, shared = choose(meta)
    X = np.empty((len(chosen), WINDOW, len(features())), np.float32)
    cap = chosen["capture"].to_numpy()
    for c in names:
        where = np.flatnonzero(cap == c)
        col = pq.read_table(DATA / "windows" / f"{c}.parquet", columns=["x"])["x"]
        X[where] = np.stack(col.take(pa.array(chosen["at"].to_numpy()[where])).to_pylist()).reshape(-1, WINDOW, X.shape[2])
    np.savez(DATA / "split.npz", X=X, y=chosen["label"].to_numpy(str), split=chosen["split"].to_numpy(str),
             group=(chosen["capture"] + "|" + chosen["session"] + "|" + chosen["block"].astype(str)).to_numpy(str),
             capture=cap.astype(str), first_frame=chosen["first_frame"].to_numpy())
    summary = {"windows": len(meta), "distinct_windows": int(counts.to_numpy().sum()),
               "classes_left_out": dropped,
               "distinct_per_class_and_split": counts.astype(int).to_dict("index"),
               "used_per_class_and_split": chosen.groupby(["label", "split"]).size().unstack(fill_value=0).astype(int).to_dict("index"),
               "windows_with_more_than_one_label": int(shared["key"].nunique()),
               "most_common_shared_labels": {" / ".join(k): int(v) for k, v in
                                             shared.groupby("key")["label"].agg(tuple).value_counts().head(8).items()}}
    json.dump(summary, open(RESULTS / "split_summary.json", "w"), indent=2)
    return {"windows": len(meta), "distinct": summary["distinct_windows"], "used": len(chosen)}


def main():
    start = sys.argv[1] if len(sys.argv) > 1 else STEPS[0]
    files = raw_files()
    RESULTS.mkdir(exist_ok=True)
    log_path = RESULTS / "batch_log.json"
    log = json.load(open(log_path)) if log_path.exists() else {}
    cluster = LocalCluster(n_workers=3, threads_per_worker=1, memory_limit="2GB", dashboard_address=None,
                           local_directory=str(DATA / "dask"))
    with cluster, Client(cluster) as client:
        for step in STEPS[STEPS.index(start):]:
            print(step, flush=True)
            t = time.time()
            result = globals()[f"step_{step}"](client, files)
            me = psutil.Process()
            peak = {"main_process_peak_mb": round(me.memory_info().peak_wset / 1e6),
                    "dask_workers_peak_mb": [round(p.memory_info().peak_wset / 1e6) for p in me.children(recursive=True)
                                             if p.is_running() and p.memory_info().rss > 5e7]}
            log[step] = {"seconds": round(time.time() - t, 1), **result, **peak}
            json.dump(log, open(log_path, "w"), indent=2)
            print(f"  {json.dumps(log[step])}", flush=True)
    shutil.rmtree(DATA / "dask", ignore_errors=True)


if __name__ == "__main__":
    main()
