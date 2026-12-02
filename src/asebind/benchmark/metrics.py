"""Metrics. ``keras_binary_accuracy`` and ``micro_auc`` reproduce what the SNPeBoT notebook printed as
"accuracy" and "auc" (Keras BinaryAccuracy / AUC over the three one-hot outputs), so our random-split number can
be compared with theirs; the multiclass metrics are the ones to read."""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    recall_score,
    roc_auc_score,
)

from asebind.benchmark.asbdata import LABELS


def _onehot(y: np.ndarray) -> np.ndarray:
    return np.eye(len(LABELS))[y]


def scores(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # folds without every class (e.g. one TF)
        return _scores(y, p)


def _scores(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    pred = p.argmax(1)
    oh = _onehot(y)
    out = {
        "n": float(len(y)),
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro", labels=range(3), zero_division=0),
        "keras_binary_accuracy": float(((p > 0.5) == oh.astype(bool)).mean()),
        "log_loss": log_loss(y, _renorm(p), labels=range(3)),
    }
    rec = recall_score(y, pred, labels=range(3), average=None, zero_division=np.nan)
    for lab, r in zip(LABELS, rec, strict=True):
        out[f"recall_{lab}"] = float(r)
    present = np.unique(y)
    out["macro_auc"] = (
        roc_auc_score(oh[:, present], p[:, present], average="macro") if len(present) > 1 else float("nan")
    )
    out["micro_auc"] = roc_auc_score(oh.ravel(), p.ravel()) if len(present) > 1 else float("nan")
    # Direction only: among true gains/losses, how often is gain vs loss ranked correctly?
    gl = y != 2
    if gl.sum() > 1 and len(np.unique(y[gl])) == 2:
        out["gain_vs_loss_auc"] = roc_auc_score(y[gl] == 0, p[gl, 0] - p[gl, 1])
    else:
        out["gain_vs_loss_auc"] = float("nan")
    return out


def flip_rate(p: np.ndarray, p_swapped: np.ndarray) -> float:
    """Share of rows whose call flips correctly when the alleles are swapped (gain<->loss, none->none)."""
    a, b = p.argmax(1), p_swapped.argmax(1)
    expected = np.array([1, 0, 2])[a]
    return float((b == expected).mean())


def _renorm(p: np.ndarray) -> np.ndarray:
    q = np.clip(p, 1e-7, 1.0)
    return q / q.sum(1, keepdims=True)
