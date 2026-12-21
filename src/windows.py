"""Packets to windows, twice: whole captures at once (batch) and one packet at a time (stream).
tests/test_windows.py and src/check_stream.py prove both give the same bytes."""
import hashlib

import numpy as np
import pandas as pd

from src.config import BLOCK_WINDOWS, SEED, SPLITS, WINDOW

SESSION_COLS = ["wlan.sa", "wlan.ta", "wlan.bssid"]   # first one present, as in the paper


def to_float32(values):
    """Text to float32. Text that is not a number, and infinity, become blank (NaN)."""
    x = pd.to_numeric(pd.Series(values, dtype=object), errors="coerce").to_numpy(np.float64)
    with np.errstate(over="ignore"):
        x = x.astype(np.float32)
    x[~np.isfinite(x)] = np.nan
    return x


def session_of(df):
    key = df[SESSION_COLS[0]]
    for c in SESSION_COLS[1:]:
        key = key.fillna(df[c])
    return key.fillna("UNKNOWN_SESSION")


def split_of(capture, session, block):
    """Same block, same split, always. Uses no feature value and no label."""
    h = hashlib.blake2b(f"{SEED}|{capture}|{session}|{block}".encode(), digest_size=8)
    u, edge = int.from_bytes(h.digest(), "big") / 2**64, 0.0
    for name, share in SPLITS:
        edge += share
        if u < edge:
            return name
    return SPLITS[-1][0]


def majority(labels):
    vals, counts = np.unique(labels, return_counts=True)
    return vals[np.argmax(counts)]


def window_key(window):
    """Fingerprint of a window's exact values; all blanks count as the same value."""
    w = np.where(np.isnan(window), np.float32(np.nan), window).astype(np.float32) + np.float32(0)
    return hashlib.blake2b(w.tobytes(), digest_size=16).digest()


def assign(ids):
    """ids: one capture's packets with frame_number, session. Returns the row order that puts
    full windows back to back, plus the session, number and block of each window."""
    codes, names = pd.factorize(ids["session"])
    order = np.lexsort((ids["frame_number"].to_numpy(), codes))
    s = codes[order]
    start = np.r_[0, np.flatnonzero(np.diff(s)) + 1]
    pos = np.arange(len(s)) - np.repeat(start, np.diff(np.r_[start, len(s)]))
    size = np.repeat(np.diff(np.r_[start, len(s)]), np.diff(np.r_[start, len(s)]))
    keep = pos < size // WINDOW * WINDOW
    order, s, pos = order[keep], s[keep], pos[keep]
    first = slice(None, None, WINDOW)
    number = pos[first] // WINDOW
    return order, pd.DataFrame({"session": names.to_numpy()[s[first]], "window": number,
                                "block": number // BLOCK_WINDOWS})


class StreamWindower:
    """Feeds on one packet at a time, in frame order, and yields a window every 10 packets
    of the same sender. Memory: at most 9 waiting packets per sender."""

    def __init__(self, features):
        self.features, self.waiting, self.count = features, {}, {}

    def push(self, packet):
        session = next((packet[c] for c in SESSION_COLS if packet.get(c)), "UNKNOWN_SESSION")
        row = to_float32([packet.get(f) or None for f in self.features])
        rows = self.waiting.setdefault(session, [])
        rows.append(row)
        if len(rows) < WINDOW:
            return None
        self.waiting[session] = []
        n = self.count[session] = self.count.get(session, -1) + 1
        return session, n, np.stack(rows)
