import numpy as np
import pandas as pd

from src.windows import StreamWindower, assign, majority, session_of, split_of, to_float32, window_key


def packets(n=997, seed=0):
    r = np.random.default_rng(seed)
    text = np.array(["1", "2.5", "0.1", "-1e40", "0x1a", "a,b", "", "nan"], dtype=object)
    df = pd.DataFrame({"frame_number": np.arange(1, n + 1),
                       "wlan.sa": r.choice(["a", "b", "c", None], n), "wlan.ta": r.choice(["t", None], n),
                       "wlan.bssid": r.choice(["z", None], n),
                       "f1": r.choice(text, n), "f2": r.choice(text, n)})
    return df.where(df.notna() & (df != ""), None)


def test_batch_equals_stream():
    df = packets()
    df["session"] = session_of(df)
    order, info = assign(df)
    X = np.stack([to_float32(df[f]) for f in ("f1", "f2")], 1)[order].reshape(-1, 10, 2)
    batch = {(s, w): x for s, w, x in zip(info["session"], info["window"], X)}
    sw = StreamWindower(["f1", "f2"])
    stream = {}
    for p in df.sample(frac=1, random_state=1).sort_values("frame_number").to_dict("records"):
        out = sw.push({k: v if isinstance(v, (str, int)) else "" for k, v in p.items()})   # as csv gives it
        if out:
            stream[out[:2]] = out[2]
    assert batch.keys() == stream.keys() and len(batch) > 50
    assert all(batch[k].tobytes() == stream[k].tobytes() for k in batch)


def test_split_is_stable_and_near_its_shares():
    s = pd.Series([split_of("Deauth", "aa", b) for b in range(20000)])
    assert s.equals(pd.Series([split_of("Deauth", "aa", b) for b in range(20000)]))
    share = s.value_counts(normalize=True)
    assert abs(share["train"] - .6) < .015 and abs(share["val"] - .1) < .015 and abs(share["test"] - .3) < .015


def test_window_key():
    a = np.array([[1, np.nan], [0, 2]], np.float32)
    b = a.copy()
    b[0, 1] = np.frombuffer(np.uint32(0x7FC00001).tobytes(), np.float32)[0]     # another NaN pattern
    b[1, 0] = -0.0
    assert window_key(a) == window_key(b)
    b[0, 0] = np.nextafter(np.float32(1), np.float32(2))
    assert window_key(a) != window_key(b)


def test_majority_ties_go_to_the_first_name():
    assert majority(["b"] * 5 + ["a"] * 5) == "a" and majority(["b"] * 6 + ["a"] * 4) == "b"
