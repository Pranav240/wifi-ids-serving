"""Fill the tables in README.md from results/. With --check, fail if they are out of date (used by the tests).

    python -m src.readme_tables
"""
import json
import re
import sys

from src.config import NETS, RESULTS, ROOT

NAMES = {"RandomForest": "Random Forest", "DecisionTree": "Decision Tree"}
VERSION = {"original": "original library", "onnx": "ONNX float32", "int8": "ONNX INT8"}


def load(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def pct(v):
    return f"{v * 100:.2f}%"


def change(v):
    return f"{(v - 1) * 100:+.1f}%"


def ab():
    rows = []
    for m in NETS:
        r = load(f"ab_{m}.json")
        (rl, rh), (al, ah) = r["latency_ratio_ci"], r["accuracy_difference_ci"]
        rows.append([f"**{m}**" + (" (primary)" if m == "CNN" else ""), f"{r['champion']['p50_ms']:.2f} → {r['challenger']['p50_ms']:.2f} ms",
                     f"{change(r['latency_ratio_p50'])} ({change(rl)} to {change(rh)})",
                     f"{pct(r['champion']['accuracy'])} → {pct(r['challenger']['accuracy'])}",
                     f"{r['accuracy_difference'] * 100:+.2f} ({al * 100:+.2f} to {ah * 100:+.2f})", f"**{r['outcome']}**"])
    return table(["Model", "p50 request, float32 → INT8", "Change (98.3% interval)", "Accuracy, float32 → INT8",
                  "Change in points (98.3% interval)", "Outcome"], rows)


def ab_detail():
    rows = []
    for m in NETS:
        r = load(f"ab_{m}.json")
        for v, name in (("champion", "float32"), ("challenger", "INT8")):
            a = r[v]
            rows.append([m, name, f"{a['windows']:,}", f"{a['p50_ms']:.2f}", f"{a['p95_ms']:.2f}", f"{a['model_p50_ms']:.3f}",
                         f"{a['macro_f1']:.3f}", f"{r['windows_per_version_needed']:,}", r["failed_requests"]])
    return table(["Model", "Version", "Windows", "p50 ms", "p95 ms", "of which model, p50 ms", "Macro-F1",
                  "Windows needed", "Failed"], rows)


def speed():
    pm = lambda r, k, d: f"{r[k]:,.{d}f} ± {r[k + '_sd']:,.{d}f}"
    rows = [[NAMES.get(r["model"], r["model"]), VERSION[r["version"]], pm(r, "p50_ms", 3), pm(r, "p95_ms", 3), pm(r, "windows_per_s", 0),
             pm(r, "peak_memory_mb", 0)] for r in load("speed.json")["rows"]]
    return table(["Model", "Version", "p50 ms", "p95 ms", "Windows per second", "Peak memory MB"], rows)


def quality():
    rows = []
    for r in load("speed.json")["rows"]:
        if r["version"] == "original":
            continue
        rows.append([NAMES.get(r["model"], r["model"]), VERSION[r["version"]], pct(r["accuracy_clean"]), f"{r['macro_f1_clean']:.3f}",
                     pct(r["accuracy_clean_without_near_copies"]), pct(r["accuracy_noisy"]), f"{r['macro_f1_noisy']:.3f}"])
    return table(["Model", "Version", "Accuracy", "Macro-F1", "Accuracy without near-copies", "Noisy accuracy", "Noisy macro-F1"], rows)


def batch():
    log = load("batch_log.json")
    what = {"ids": "Read sender, order and label", "assign": "Build windows, assign blocks to splits", "features": "Choose features (training rows only)",
            "values": "Read the chosen features", "windows": "Write windows to Parquet", "dedupe": "Remove duplicates, final split"}
    count = {"ids": "rows_read_now", "assign": "packets", "features": "rows_used", "values": "rows_read_now", "windows": "windows", "dedupe": "distinct"}
    unit = {"windows": "windows", "dedupe": "distinct windows"}
    rows = [[what[k], f"{v[count[k]]:,} {unit.get(k, 'packets')}", f"{v['seconds']:,.0f}", f"{v['main_process_peak_mb']:,}",
             f"{max(v['dask_workers_peak_mb']):,}"] for k, v in log.items()]
    rows.append(["**Total**", "", f"**{sum(v['seconds'] for v in log.values()):,.0f}**", "", ""])
    return table(["Step", "Out of it", "Seconds", "Peak MB so far, main process", "Peak MB so far, largest of 3 workers"], rows)


def classes():
    s, near = load("split_summary.json"), load("near_copies.json")["share_per_class"]
    rows = [[c, f"{sum(v.values()):,}", *(f"{s['used_per_class_and_split'][c][k]:,}" for k in ("train", "val", "test")), f"{near[c] * 100:.0f}%"]
            for c, v in s["distinct_per_class_and_split"].items() if c in s["used_per_class_and_split"]]
    return table(["Class", "Distinct windows", "Train", "Validation", "Test", "Near-copies in test"], rows)


BLOCKS = {f.__name__: f for f in (ab, ab_detail, speed, quality, batch, classes)}


def fill(text):
    for name, f in BLOCKS.items():
        text, n = re.subn(rf"(<!-- {name} -->\n)(?:.*?\n)?(<!-- /{name} -->)", lambda m: m[1] + f() + "\n" + m[2], text, flags=re.S)
        assert n == 1, f"README.md needs exactly one {name} block"
    return text


def main():
    path = ROOT / "README.md"
    old = path.read_text(encoding="utf-8")
    new = fill(old)
    if "--check" in sys.argv:
        sys.exit(0 if new == old else "README.md tables are out of date: run python -m src.readme_tables")
    path.write_text(new, encoding="utf-8")


if __name__ == "__main__":
    main()
