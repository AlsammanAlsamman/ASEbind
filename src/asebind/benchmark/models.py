"""Models compared in the re-test. Each takes the row table, builds its own features and returns
probabilities in ``LABELS`` order (gained, lost, none)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from asebind.benchmark.asbdata import LABELS, swap_alleles
from asebind.benchmark.features import FEATURE_SETS

LABEL_INDEX = {lab: i for i, lab in enumerate(LABELS)}
SWAP_COLS = [LABEL_INDEX["lost"], LABEL_INDEX["gained"], LABEL_INDEX["none"]]


def encode(labels: pd.Series) -> np.ndarray:
    return labels.map(LABEL_INDEX).to_numpy(dtype=int)


class SkModel:
    def __init__(self, name: str, features: str, estimator_factory, seed: int = 0) -> None:
        self.name, self.features, self._factory, self.seed = name, features, estimator_factory, seed

    def fit(self, df: pd.DataFrame) -> SkModel:
        self.est = self._factory(self.seed)
        self.est.fit(FEATURE_SETS[self.features](df), encode(df["label"]))
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        p = self.est.predict_proba(FEATURE_SETS[self.features](df))
        out = np.zeros((len(df), len(LABELS)))
        out[:, self.est.classes_] = p
        return out


class Antisymmetric:
    """I-12: train on both allele orders and average P(x) with the label-swapped P(swap(x)).

    P(gained | ref,alt) = P(lost | alt,ref) holds exactly by construction.
    """

    def __init__(self, base) -> None:
        self.base = base
        self.name = base.name + "+antisym"
        self.features = base.features

    def fit(self, df: pd.DataFrame) -> Antisymmetric:
        self.base.fit(pd.concat([df, swap_alleles(df)], ignore_index=True))
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        p = self.base.predict_proba(df)
        q = self.base.predict_proba(swap_alleles(df))[:, SWAP_COLS]
        return (p + q) / 2


class SnpebotCNN:
    """Our re-implementation of the SNPeBoT CNN from the published description (fixed hyperparameters):
    Conv2D 4-4 (2x2, same, relu) -> MaxPool (2,1) -> Conv2D 48-96 -> MaxPool (2,2) -> Dense 64 -> softmax 3;
    Adam 1e-3, categorical cross-entropy, 40 epochs, batch 64, class weights max/count. Needs tensorflow."""

    features = "cnn_grid"

    def __init__(self, name: str = "cnn_snpebot", epochs: int = 40, seed: int = 0) -> None:
        self.name, self.epochs, self.seed = name, epochs, seed

    def fit(self, df: pd.DataFrame) -> SnpebotCNN:
        import tensorflow as tf

        tf.keras.utils.set_random_seed(self.seed)
        layers = tf.keras.layers
        m = tf.keras.Sequential(
            [
                tf.keras.Input(shape=(8, 4, 1)),
                layers.Conv2D(4, (2, 2), padding="same", activation="relu"),
                layers.Conv2D(4, (2, 2), padding="same", activation="relu"),
                layers.MaxPool2D(pool_size=(2, 1)),
                layers.Conv2D(48, (2, 2), padding="same", activation="relu"),
                layers.Conv2D(96, (2, 2), padding="same", activation="relu"),
                layers.MaxPool2D(pool_size=(2, 2)),
                layers.Flatten(),
                layers.Dense(64, activation="relu"),
                layers.Dense(3, activation="softmax"),
            ]
        )
        m.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3), loss="categorical_crossentropy")
        y = encode(df["label"])
        counts = np.bincount(y, minlength=3)
        cw = {i: counts.max() / c for i, c in enumerate(counts) if c > 0}
        x = FEATURE_SETS["cnn_grid"](df)
        m.fit(
            x,
            tf.keras.utils.to_categorical(y, 3),
            epochs=self.epochs,
            batch_size=64,
            shuffle=True,
            class_weight=cw,
            verbose=0,
        )
        self.model = m
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.model.predict(FEATURE_SETS["cnn_grid"](df), verbose=0, batch_size=1024)


def _lr(seed: int):
    return make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)
    )


def _hgb(seed: int):
    return HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        class_weight="balanced",
        random_state=seed,
    )


def build(name: str, seed: int = 0, cnn_epochs: int = 40):
    """Model by name; ``+antisym`` suffix wraps it (I-12)."""
    if name.endswith("+antisym"):
        return Antisymmetric(build(name.removesuffix("+antisym"), seed, cnn_epochs))
    table = {
        "lr_delta_motif": lambda: SkModel("lr_delta_motif", "delta_motif", _lr, seed),
        "lr_delta_escore": lambda: SkModel("lr_delta_escore", "delta_escore", _lr, seed),
        "lr_engineered": lambda: SkModel("lr_engineered", "engineered", _lr, seed),
        "hgb_engineered": lambda: SkModel("hgb_engineered", "engineered", _hgb, seed),
        "cnn_snpebot": lambda: SnpebotCNN(epochs=cnn_epochs, seed=seed),
    }
    if name not in table:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(table)} (+antisym)")
    return table[name]()


DEFAULT_MODELS = (
    "lr_delta_motif",
    "lr_delta_escore",
    "lr_engineered",
    "hgb_engineered",
    "hgb_engineered+antisym",
    "cnn_snpebot",
)
