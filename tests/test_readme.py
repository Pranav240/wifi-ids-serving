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


def test_claims_about_int8_and_the_cloud_match_the_results():
    text = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
    models, cloud = load("int8_cpu.json")["models"], load("cloud_check.json")
    size = lambda b: [models[m]["laptop_accuracy_by_batch_size"]["int8"][b] * 100 for m in ("LSTM", "Transformer")]
    one = lambda m: models[m]["one_at_a_time"]
    for part in ("One at a time they reach {:.1f}% and {:.1f}%".format(*size("1")),
                 "batches of 64 {:.1f}% and {:.1f}%".format(*size("64")),
                 "batches of 1,000 only {:.1f}% and {:.1f}%".format(*size("1000")),
                 *("from {:.1f}% to {:.1f}%".format(one(m)["int8_laptop"]["accuracy"] * 100, one(m)["int8_no_vnni"]["accuracy"] * 100)
                   for m in ("LSTM", "Transformer")),
                 f"the laptop for {cloud['champion']['same_class_as_local']} of 100 windows, INT8 for {cloud['challenger']['same_class_as_local']} of 100",
                 f"A request took {cloud['champion']['p50_ms']:.0f} ms (p50, float32), of which the model {cloud['champion']['model_p50_ms']:.1f} ms"):
        assert part in text, part
    assert one("CNN")["different_class"] == 0 and len(set(models["CNN"]["laptop_accuracy_by_batch_size"]["int8"].values())) == 1
    assert all(len(set(m["laptop_accuracy_by_batch_size"]["fp32"].values())) == 1 for m in models.values())
    assert (one("LSTM")["different_class"], one("Transformer")["different_class"]) == (16, 34)
    assert set(cloud["refused"].values()) <= {401, 403} and cloud["windows_per_version"] == 100
    assert cloud["champion"]["failed"] == cloud["challenger"]["failed"] == 0
