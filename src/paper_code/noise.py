"""Copied unchanged from wifi-ids-aggregation-not-architecture, scripts/10_split_variance.py.
tests/test_paper_code.py checks that the code is still identical."""
import numpy as np

TRAIN_NOISE_LEVEL = 0.10
TRAIN_MISSING_RATE = 0.08
TEST_NOISE_LEVEL = 0.25
TEST_MISSING_RATE = 0.15
TEST_SIGN_FLIP_RATE = 0.03


def augment_with_noise(X, feature_std, rng):
    X_noisy = X.copy()
    gaussian = rng.normal(0, TRAIN_NOISE_LEVEL, size=X.shape) * feature_std
    X_noisy = X_noisy + gaussian
    missing_mask = rng.random(X.shape) < TRAIN_MISSING_RATE
    X_noisy = np.where(missing_mask, 0.0, X_noisy)
    return X_noisy.astype(np.float32)


def apply_test_noise(X, feature_std, rng):
    X_noisy = X.copy()
    gaussian = rng.normal(0, TEST_NOISE_LEVEL, size=X.shape) * feature_std
    X_noisy = X_noisy + gaussian
    missing_mask = rng.random(X.shape) < TEST_MISSING_RATE
    X_noisy = np.where(missing_mask, 0.0, X_noisy)
    flip_mask = rng.random(X.shape) < TEST_SIGN_FLIP_RATE
    X_noisy = np.where(flip_mask, -X_noisy, X_noisy)
    return X_noisy.astype(np.float32)
