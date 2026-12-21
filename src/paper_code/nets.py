"""Copied unchanged from wifi-ids-aggregation-not-architecture, scripts/05_train_flattened_ablation.py (CNN, LSTM) and 10_split_variance.py.
tests/test_paper_code.py checks that the code is still identical."""
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

from src.paper_code.noise import augment_with_noise


def build_cnn(window_size, n_features, n_classes):
    model = models.Sequential([
        layers.Input(shape=(window_size, n_features)),
        layers.Conv1D(64, 3, activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling1D(2),
        layers.Conv1D(128, 3, activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.GlobalAveragePooling1D(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(n_classes, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def build_lstm(window_size, n_features, n_classes):
    model = models.Sequential([
        layers.Input(shape=(window_size, n_features)),
        layers.LSTM(64, return_sequences=False),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(n_classes, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


class NoiseAugmentedSequence(tf.keras.utils.Sequence):
    def __init__(self, X, y, feature_std, batch_size, seed):
        super().__init__()
        self.X, self.y = X, y
        self.feature_std = feature_std
        self.batch_size = batch_size
        self.rng = np.random.RandomState(seed)

    def __len__(self):
        return int(np.ceil(len(self.X) / self.batch_size))

    def __getitem__(self, idx):
        s, e = idx * self.batch_size, (idx + 1) * self.batch_size
        Xb, yb = self.X[s:e], self.y[s:e]
        Xn = augment_with_noise(Xb, self.feature_std, self.rng)
        mask = self.rng.random(len(Xb)) < 0.5
        return np.where(mask[:, None, None], Xn, Xb), yb

    def on_epoch_end(self):
        p = self.rng.permutation(len(self.X))
        self.X, self.y = self.X[p], self.y[p]


def positional_encoding(window_size, d_model):
    positions = np.arange(window_size)[:, np.newaxis]
    dims = np.arange(d_model)[np.newaxis, :]
    rates = 1 / np.power(10000, (2 * (dims // 2)) / np.float32(d_model))
    ang = positions * rates
    ang[:, 0::2] = np.sin(ang[:, 0::2])
    ang[:, 1::2] = np.cos(ang[:, 1::2])
    return tf.constant(ang[np.newaxis, ...], dtype=tf.float32)


def encoder_block(x, num_heads, d_model, ff_dim, dropout):
    a = layers.MultiHeadAttention(num_heads=num_heads,
                                   key_dim=d_model // num_heads)(x, x)
    a = layers.Dropout(dropout)(a)
    x = layers.LayerNormalization(epsilon=1e-6)(x + a)
    f = layers.Dense(ff_dim, activation="relu")(x)
    f = layers.Dense(d_model)(f)
    f = layers.Dropout(dropout)(f)
    return layers.LayerNormalization(epsilon=1e-6)(x + f)


def build_transformer(W, F, n_classes, p):
    inp = layers.Input(shape=(W, F))
    x = layers.Dense(p["d_model"])(inp)
    x = x + positional_encoding(W, p["d_model"])
    for _ in range(p["num_layers"]):
        x = encoder_block(x, p["num_heads"], p["d_model"], p["ff_dim"], p["dropout"])
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(p["dropout"])(x)
    out = layers.Dense(n_classes, activation="softmax")(x)
    m = models.Model(inp, out)
    m.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=p["learning_rate"]),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m
