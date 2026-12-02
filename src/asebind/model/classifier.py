"""Antisymmetric, calibrated 3-class model: P(gain), P(loss), P(none) for the alt allele vs the ref allele.

- Trained on both allele orders (each row and its swap, with gain/loss exchanged), I-12.
- Prediction averages p(x) and the class-permuted p(swap x), so P(gain | x) == P(loss | swap x) exactly.
- Calibration (I-15) on out-of-fold predictions: one isotonic map shared by gain and loss (keeps the symmetry)
  and one for none, then renormalised.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression

from asebind import __version__
from asebind.model.features import FEATURES, swap

LABELS = ("gained", "lost", "none")
SWAP_CLASSES = [1, 0, 2]


def encode(labels: pd.Series | np.ndarray) -> np.ndarray:
    m = {lab: i for i, lab in enumerate(LABELS)}
    return np.array([m[x] for x in labels])


@dataclass
class Calibrator:
    change: IsotonicRegression | None = None
    none: IsotonicRegression | None = None

    def fit(self, p: np.ndarray, y: np.ndarray) -> Calibrator:
        x = np.concatenate([p[:, 0], p[:, 1]])
        t = np.concatenate([y == 0, y == 1]).astype(float)
        self.change = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(x, t)
        self.none = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(p[:, 2], y == 2)
        return self

    def __call__(self, p: np.ndarray) -> np.ndarray:
        if self.change is None or self.none is None:
            return p
        q = np.column_stack(
            [self.change.predict(p[:, 0]), self.change.predict(p[:, 1]), self.none.predict(p[:, 2])]
        )
        return q / q.sum(1, keepdims=True)


@dataclass
class BindingModel:
    seed: int = 0
    params: dict = field(
        default_factory=lambda: {
            "max_iter": 400,
            "learning_rate": 0.06,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 40,
            "l2_regularization": 1.0,
            "early_stopping": True,
            "validation_fraction": 0.1,
            "n_iter_no_change": 20,
            "class_weight": "balanced",
        }
    )
    features: list[str] = field(default_factory=lambda: list(FEATURES))
    calibrator: Calibrator = field(default_factory=Calibrator)
    est: HistGradientBoostingClassifier | None = None
    info: dict = field(default_factory=dict)
    all_nan: list[str] = field(default_factory=list)  # features with no value in training: used as constant 0

    def _frame(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X[self.features].astype(float)
        if self.all_nan:
            X = X.assign(**{c: 0.0 for c in self.all_nan})
        return X

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> BindingModel:
        self.all_nan = [c for c in self.features if X[c].isna().all()]
        X = self._frame(X)
        Xa = pd.concat([X, swap(X)], ignore_index=True)
        ya = np.concatenate([y, np.array(SWAP_CLASSES)[y]])
        self.est = HistGradientBoostingClassifier(random_state=self.seed, **self.params).fit(
            Xa.to_numpy(), ya
        )
        return self

    def predict_raw(self, X: pd.DataFrame) -> np.ndarray:
        assert self.est is not None, "model not fitted"
        X = self._frame(X)
        p = self.est.predict_proba(X.to_numpy())
        ps = self.est.predict_proba(swap(X).to_numpy())
        return (p + ps[:, SWAP_CLASSES]) / 2

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.calibrator(self.predict_raw(X))

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        meta = {
            "asebind_version": __version__,
            "classes": LABELS,
            "features": self.features,
            "params": self.params,
            "seed": self.seed,
            **self.info,
        }
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2, default=str) + "\n", encoding="utf-8")
        return path

    @staticmethod
    def load(path: str | Path) -> BindingModel:
        m = joblib.load(path)
        if not isinstance(m, BindingModel):
            raise TypeError(f"{path}: not an ASEbind model")
        return m
