"""Blank filling and scaling, learned from training windows only and shared by training and serving."""
import json
import warnings

import numpy as np


def fit(X_train, features, classes):
    flat = X_train.reshape(-1, X_train.shape[-1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # a feature that is always blank
        fill = np.nan_to_num(np.nanmedian(flat, axis=0), nan=0.0).astype(np.float64)
    filled = np.where(np.isnan(flat), fill, flat).astype(np.float64)
    scale = filled.std(axis=0)
    return {"features": list(features), "classes": list(classes), "fill": fill.tolist(),
            "mean": filled.mean(axis=0).tolist(), "scale": np.where(scale == 0, 1.0, scale).tolist()}


def apply(X, p):
    X = np.where(np.isnan(X), np.asarray(p["fill"]), X)
    return ((X - np.asarray(p["mean"])) / np.asarray(p["scale"])).astype(np.float32)


def load(path):
    return json.load(open(path, encoding="utf-8"))
