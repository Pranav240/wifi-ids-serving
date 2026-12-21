"""Copied unchanged from wifi-ids-aggregation-not-architecture, scripts/01_select_features.py.
tests/test_paper_code.py checks that the code is still identical."""
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.preprocessing import LabelEncoder

LABEL_COL = "Label"
ID_LIKE_COLS = {
    "frame.time", "frame.time_epoch", "frame.time_delta_displayed",
    "frame.number", "frame.time_relative",
    "wlan.sa", "wlan.da", "wlan.bssid", "wlan.ta", "wlan.ra", "wlan.ssid",
    "wlan.country_info.code", "ip.src", "ip.dst",
    LABEL_COL,
}
LEAKY_SESSION_COLS = {
    "radiotap.mactime", "radiotap.timestamp.ts",
    "wlan.fixed.timestamp", "wlan_radio.timestamp",
    "wlan_radio.start_tsf", "wlan_radio.end_tsf",
    "wlan_radio.channel", "wlan_radio.frequency", "radiotap.channel.freq",
}
ID_LIKE_COLS = ID_LIKE_COLS | LEAKY_SESSION_COLS
MISSING_THRESHOLD = 0.95    # drop feature if >95% missing/zero-filled-NaN
VARIANCE_THRESHOLD = 1e-6   # drop near-constant features
CORR_THRESHOLD = 0.95       # drop redundant features above this correlation
CUM_IMPORTANCE_TARGET = 0.95
RANDOM_SEED = 42


def coerce_numeric_features(df):
    feature_cols = [c for c in df.columns if c not in ID_LIKE_COLS]
    numeric_cols = []
    for c in feature_cols:
        coerced = pd.to_numeric(df[c], errors="coerce")
        # keep only columns that are actually numeric-representable
        # (i.e. not almost entirely NaN just from failed coercion of text)
        non_null_after = coerced.notna().sum()
        non_null_before = df[c].notna().sum()
        if non_null_before > 0 and (non_null_after / max(non_null_before, 1)) > 0.5:
            df[c] = coerced
            numeric_cols.append(c)
    print(f"Numeric-coercible feature columns: {len(numeric_cols)} / {len(feature_cols)}")
    return df, numeric_cols


def filter_missing_and_variance(df, numeric_cols):
    kept = []
    for c in numeric_cols:
        col = df[c]
        missing_frac = col.isna().mean()
        # protocol-absent fields are typically 0/NaN — treat NaN as "absent"
        filled = col.fillna(0)
        var = filled.var()
        if missing_frac > MISSING_THRESHOLD:
            continue
        if var is None or var < VARIANCE_THRESHOLD:
            continue
        kept.append(c)
    print(f"Kept after missingness/variance filter: {len(kept)} / {len(numeric_cols)}")
    return kept


def rank_by_importance(df, feature_cols, label_col):
    X = df[feature_cols].fillna(0).replace([np.inf, -np.inf], 0).astype(np.float32)
    le = LabelEncoder()
    y_raw = df[label_col].astype(str)

    print(f"\n  Label distribution in pooled sample BEFORE encoding:")
    print(df[label_col].astype(str).value_counts())

    y = le.fit_transform(y_raw)
    print(f"  Unique classes found: {len(le.classes_)}")
    if len(le.classes_) < 2:
        raise ValueError(
            f"Only {len(le.classes_)} class(es) present in the pooled "
            f"sample — XGBoost cannot learn anything. The sample is "
            f"almost certainly dominated by a single label (likely "
            f"'Normal', since attacks are injected partway through each "
            f"raw file). Increase SAMPLE_ROWS_PER_FOLDER or sample from "
            f"later in each file / multiple files per folder instead of "
            f"just the first N rows of file 0."
        )

    print(f"  X shape: {X.shape} | any NaN: {X.isna().any().any()} | "
          f"any inf: {np.isinf(X.values).any()}")
    print(f"  X column variance (min/max): "
          f"{X.var().min():.6f} / {X.var().max():.6f}")

    model = xgb.XGBClassifier(
        n_estimators=150, max_depth=6, random_state=RANDOM_SEED,
        eval_metric="mlogloss", tree_method="hist",
    )
    model.fit(X, y)
    raw_importances = model.feature_importances_
    n_nan = np.isnan(raw_importances).sum()
    if n_nan > 0:
        print(f"  NOTE: {n_nan} features had NaN importance "
              f"(never used in any tree split) — treated as 0")
    importances = pd.Series(np.nan_to_num(raw_importances, nan=0.0), index=feature_cols)
    importances = importances.sort_values(ascending=False)

    total = importances.sum()
    print(f"  Importance sum check: {total:.6f} (should be ~1.0)")
    print(f"  Top feature: {importances.index[0]} = {importances.iloc[0]:.4f}")
    if len(importances) > 1:
        print(f"  2nd feature: {importances.index[1]} = {importances.iloc[1]:.4f}")

    return importances


def prune_correlated(df, ranked_features):
    X = df[ranked_features].fillna(0).replace([np.inf, -np.inf], 0)
    corr = X.corr().abs()

    dropped = set()
    kept = []
    for feat in ranked_features:  # already sorted by importance, descending
        if feat in dropped:
            continue
        kept.append(feat)
        # drop anything highly correlated with this (higher-importance) feature
        correlated_with = corr.index[(corr[feat] > CORR_THRESHOLD) & (corr.index != feat)]
        for other in correlated_with:
            if other not in kept:
                dropped.add(other)

    print(f"Dropped {len(dropped)} redundant features (corr > {CORR_THRESHOLD})")
    return kept


def select_by_cumulative_importance(importances, kept_features):
    ranked_kept = importances.loc[kept_features].sort_values(ascending=False)
    total = ranked_kept.sum()
    if total <= 0 or np.isnan(total):
        raise ValueError(
            f"Cumulative importance sum is {total} — something is wrong "
            f"upstream (all-zero or NaN importances). Inspect the raw "
            f"XGBoost importances before proceeding; do not trust a "
            f"downstream feature count computed from this."
        )
    cum = ranked_kept.cumsum() / total

    top_share = ranked_kept.iloc[0] / total
    if top_share > 0.5:
        print(f"  WARNING: single top feature ('{ranked_kept.index[0]}') "
              f"holds {top_share*100:.1f}% of total importance on its own. "
              f"This is a red flag for leakage (e.g. a feature that "
              f"fingerprints the capture session rather than reflecting "
              f"attack behavior) — inspect this feature manually before "
              f"trusting the selection.")

    n_needed = (cum <= CUM_IMPORTANCE_TARGET).sum() + 1
    n_needed = min(n_needed, len(ranked_kept))
    final_features = ranked_kept.index[:n_needed].tolist()
    print(f"\nSelected {len(final_features)} features covering "
          f"~{CUM_IMPORTANCE_TARGET*100:.0f}% cumulative importance")
    return final_features, ranked_kept
