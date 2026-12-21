"""Do the batch windows equal windows built one packet at a time from the raw CSV text?
Reads the first files of four captures with Python's csv module, like a live feed would.

    python -m src.check_stream
"""
import csv
import json

import numpy as np
import pyarrow.parquet as pq

from src.batch import capture_of, features, raw_files, split_key
from src.config import DATA, RESULTS, WINDOW
from src.windows import StreamWindower

CAPTURES, FILES = ["Deauth", "Kr00k", "SSDP", "SQL_Injection"], 3


def main():
    F, report = features(), {}
    for c in CAPTURES:
        sw, stream, packets = StreamWindower(F), {}, 0
        for path in [f for f in raw_files() if capture_of(f) == c][:FILES]:
            with open(path, encoding="utf-8", errors="replace", newline="") as fh:
                for packet in csv.DictReader(fh):
                    if packet.get("Label") and packet.get("frame.number"):
                        packets += 1
                        out = sw.push(packet)
                        if out:
                            stream[split_key(out[0]), out[1]] = out[2]
        t = pq.read_table(DATA / "windows" / f"{c}.parquet", columns=["session", "window", "x"]).to_pandas()
        t = t[[k in stream for k in zip(t["session"], t["window"])]]
        same = sum(np.array_equal(np.asarray(x, np.float32).reshape(WINDOW, -1), stream[s, w], equal_nan=True)
                   for s, w, x in zip(t["session"], t["window"], t["x"]))
        report[c] = {"packets": packets, "stream_windows": len(stream), "found_in_batch": len(t), "identical": int(same)}
        print(c, report[c], flush=True)
    json.dump(report, open(RESULTS / "batch_vs_stream.json", "w"), indent=2)
    assert all(r["stream_windows"] == r["found_in_batch"] == r["identical"] for r in report.values())


if __name__ == "__main__":
    main()
