"""Not in the plan (DEVIATIONS.md, A2): where does the LightGBM training go wrong? Validation accuracy and loss by number of
boosting rounds, on the saved model. Nothing is retrained.

    python -m src.lightgbm_failure
"""
import json
import pickle

import numpy as np
from sklearn.metrics import accuracy_score, log_loss

from src.config import MODELS, RESULTS
from src.train import load


def main():
    model = pickle.load(open(MODELS / "native" / "LightGBM.pkl", "rb"))
    Z, y = load("val")
    X, rows = Z.reshape(len(Z), -1), []
    rounds = model.booster_.num_trees() // model.n_classes_
    for n in [k for k in (5, 10, 20, 30, 40, 60, 80, 100, 120, 140, rounds) if k <= rounds]:
        p = model.predict_proba(X, num_iteration=n)
        raw = model.booster_.predict(X[:500], num_iteration=n, raw_score=True)
        rows.append({"rounds": n, "val_accuracy": round(float(accuracy_score(y, p.argmax(1))), 4),
                     "val_log_loss": round(float(log_loss(y, np.clip(p, 1e-15, 1), labels=range(p.shape[1]))), 4),
                     "largest_raw_score": float(np.abs(raw).max())})
        print(rows[-1], flush=True)
    json.dump({"rounds_asked": 300, "rounds_built": rounds, "by_rounds": rows}, open(RESULTS / "lightgbm_failure.json", "w"), indent=1)


if __name__ == "__main__":
    main()
