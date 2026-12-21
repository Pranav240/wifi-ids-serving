import json

from src import readme_tables
from src.config import RESULTS, ROOT


def load(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def test_tables_match_the_results():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "| **CNN** (primary) |" in text and readme_tables.fill(text) == text


def test_numbers_in_the_text_match_the_results():
    text = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
    split, near, stream = load("split_summary.json"), load("near_copies.json"), load("batch_vs_stream.json")
    speed = {(r["model"], r["version"]): r for r in load("speed.json")["rows"]}
    cnn = speed["CNN", "onnx"]
    for part in (f"{split['windows']:,} windows, of which {split['distinct_windows']:,} are distinct",
                 f"{near['share'] * 100:.1f}% of test windows equal a training window",
                 f"scores {cnn['accuracy_clean_without_near_copies'] * 100:.2f}% instead of {cnn['accuracy_clean'] * 100:.2f}%",
                 f"{sum(r['identical'] for r in stream.values()):,} windows built one packet at a time",
                 f"{near['test_windows']:,} test windows, each sent once",
                 f"{split['windows_with_more_than_one_label']} windows occur both as Kr00k and as Disas",
                 f"LightGBM's training broke down** ({speed['LightGBM', 'onnx']['accuracy_clean'] * 100:.0f}% accuracy)"):
        assert part in text, part
    assert split["classes_left_out"] == ["SQL_Injection"]
    assert sum(split["distinct_per_class_and_split"]["SQL_Injection"].values()) == 73


def test_claims_about_speed_match_the_results():
    speed = {(r["model"], r["version"]): r for r in load("speed.json")["rows"]}
    nets = ("CNN", "LSTM", "Transformer")
    gain = lambda m: speed[m, "original"]["p50_ms"] / speed[m, "onnx"]["p50_ms"]
    assert round(min(map(gain, nets))) == 3 and round(max(map(gain, nets))) == 13 and gain("RandomForest") > 100
    assert all(speed[m, "int8"]["p50_ms"] > speed[m, "onnx"]["p50_ms"] for m in nets)
    champion = {m: load(f"ab_{m}.json")["champion"] for m in nets}
    share = {m: a["model_p50_ms"] / a["p50_ms"] for m, a in champion.items()}
    assert round(share["CNN"], 2) == 0.08 and share["LSTM"] < 0.10
    assert all(1 <= round((load(f"ab_{m}.json")["latency_ratio_p50"] - 1) * 100) <= 2 for m in nets)
    export = load("export.json")
    assert all(export[m]["int8_kb"] < export[m]["onnx_kb"] / 2 for m in nets)
