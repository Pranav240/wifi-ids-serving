"""Fixed settings. Every value here is stated in PLAN.md; do not change one without a deviation note."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = Path(os.environ.get("AWID3_DIR", r"D:\awid3\CSV"))
DATA, RESULTS, MODELS = ROOT / "data", ROOT / "results", ROOT / "models"

SEED = 42
WINDOW = 10
BLOCK_WINDOWS = 20                                   # neighbouring windows kept in one split
SPLITS = (("train", 0.60), ("val", 0.10), ("test", 0.30))
CAPS = {"train": 7000, "val": 1500, "test": 5000}    # distinct windows per class
MIN_CLASS_TOTAL, MIN_CLASS_TEST = 200, 30            # distinct windows, else class left out
FEATURE_FILES_PER_CAPTURE, FEATURE_ROWS = 4, 1500    # rows per capture: attack and Normal each

NETS = ["CNN", "LSTM", "Transformer"]
TREES = ["RandomForest", "XGBoost", "LightGBM", "DecisionTree"]
PRIMARY = "CNN"

BENCH_REPEATS, BENCH_WINDOWS, BENCH_WARMUP, BENCH_BATCH = 5, 2000, 200, 64

AB_ALPHA = 0.05 / len(NETS)                          # Bonferroni over the three A/B tests
AB_SPEED_MARGIN = 0.10                               # smallest latency change that matters
AB_ACC_MARGIN = 0.01                                 # largest accuracy loss that is acceptable
AB_BOOTSTRAP, AB_CHUNK, AB_WARMUP = 5000, 100, 500
