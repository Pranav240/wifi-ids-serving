"""Train the seven models once, with the paper's settings. Scores on the test set come later, in src/bench.py.

    python -m src.train                 all models
    python -m src.train CNN XGBoost     some of them
"""
import json
import os
import pickle
import sys
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np

from src import leaks, preprocess
from src.config import DATA, MODELS, NETS, RESULTS, ROOT, SEED, TREES, WINDOW
from src.paper_code.noise import augment_with_noise

EPOCHS, BATCH_SIZE, PATIENCE = 30, 64, 5              # paper, stage 10


def prepare():
    """Split file to model input. Applies the second duplicate check and all leak checks."""
    d = np.load(DATA / "split.npz")
    X, y, split, group = d["X"], d["y"], d["split"], d["group"]
    features = json.load(open(RESULTS / "features.json"))["features"]
    params = preprocess.fit(X[split == "train"], features, sorted(set(y)))
    drop = leaks.copies_of_training(preprocess.apply(X, params), split)
    X, y, split, group = X[~drop], y[~drop], split[~drop], group[~drop]
    Z = preprocess.apply(X, params)
    report = leaks.check(X, Z, y, split, group, features, params)
    report["removed_after_filling_blanks"] = int(drop.sum())
    report["test_windows_per_class"] = {str(c): int(((y == c) & (split == "test")).sum()) for c in params["classes"]}
    MODELS.mkdir(exist_ok=True)
    json.dump(params, open(MODELS / "preprocess.json", "w"), indent=1)
    json.dump(report, open(RESULTS / "leak_checks.json", "w"), indent=2)
    np.savez(DATA / "model_input.npz", X=X, Z=Z, y=np.searchsorted(params["classes"], y), split=split, group=group)
    return report


def load(part):
    d = np.load(DATA / "model_input.npz")
    m = d["split"] == part
    return d["Z"][m], d["y"][m].astype(int)


def feature_std(Z):
    s = Z.reshape(-1, Z.shape[-1]).std(axis=0)
    return np.where(s == 0, 1.0, s)


def make_tree(name, seed=SEED):
    import lightgbm as lgb
    import xgboost as xgb
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.tree import DecisionTreeClassifier
    return {"DecisionTree": lambda: DecisionTreeClassifier(random_state=seed, max_depth=20),
            "RandomForest": lambda: RandomForestClassifier(n_estimators=200, max_depth=20, random_state=seed, n_jobs=-1),
            "XGBoost": lambda: xgb.XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.1, random_state=seed,
                                                 eval_metric="mlogloss", tree_method="hist"),
            "LightGBM": lambda: lgb.LGBMClassifier(n_estimators=300, max_depth=8, learning_rate=0.1, num_leaves=255,
                                                   random_state=seed, deterministic=True, force_col_wise=True,
                                                   verbosity=-1)}[name]()


def train_tree(name, Z, y):
    flat = Z.reshape(len(Z), -1)
    std = flat.std(axis=0)
    noisy = augment_with_noise(flat, np.where(std == 0, 1.0, std), np.random.RandomState(SEED + 1000))
    model = make_tree(name).fit(np.concatenate([flat, noisy]), np.concatenate([y, y]))
    with open(MODELS / "native" / f"{name}.pkl", "wb") as f:
        pickle.dump(model, f)
    return {}


def train_net(name, Z, y, Zv, yv, n_classes):
    import tensorflow as tf
    from src.paper_code import nets
    tf.keras.utils.set_random_seed(SEED)
    F = Z.shape[2]
    params = json.load(open(ROOT / "src" / "paper_code" / "transformer_params.json"))
    net = {"CNN": lambda: nets.build_cnn(WINDOW, F, n_classes), "LSTM": lambda: nets.build_lstm(WINDOW, F, n_classes),
           "Transformer": lambda: nets.build_transformer(WINDOW, F, n_classes, params)}[name]()
    stop = tf.keras.callbacks.EarlyStopping(patience=PATIENCE, restore_best_weights=True)
    seq = nets.NoiseAugmentedSequence(Z, y, feature_std(Z), BATCH_SIZE, SEED + 2000)
    h = net.fit(seq, validation_data=(Zv, yv), epochs=EPOCHS, callbacks=[stop], verbose=2)
    net.save(MODELS / "native" / f"{name}.keras")
    return {"epochs": len(h.history["loss"]), "best_val_loss": round(min(h.history["val_loss"]), 4)}


def main():
    names = sys.argv[1:] or NETS + TREES
    (MODELS / "native").mkdir(parents=True, exist_ok=True)
    if not (DATA / "model_input.npz").exists():
        print(json.dumps(prepare(), indent=2), flush=True)
    (Z, y), (Zv, yv) = load("train"), load("val")
    n_classes = len(preprocess.load(MODELS / "preprocess.json")["classes"])
    for name in names:
        t = time.time()
        out = train_net(name, Z, y, Zv, yv, n_classes) if name in NETS else train_tree(name, Z, y)
        out = {"seconds": round(time.time() - t), "training_windows": len(Z), **out}
        (RESULTS / "training").mkdir(exist_ok=True)
        json.dump(out, open(RESULTS / "training" / f"{name}.json", "w"), indent=2)
        print(name, out, flush=True)


if __name__ == "__main__":
    main()
