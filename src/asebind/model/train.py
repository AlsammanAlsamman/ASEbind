"""Phase 3 evaluation and final training on ADASTRA labels.

Models compared on the same grouped folds (by SNP, chromosome, TF):
- ``pwm_delta_lr``: logistic regression on the PWM change and site strength only (the plain PWM rule);
- ``hgb``: gradient boosting on all features, one allele order, uncalibrated;
- ``asebind``: the ASEbind model (both orders, exactly antisymmetric, calibrated inside the training fold);
- ``asebind_pwm_only``: the same without E-score features (the PWM-only tier, I-18).
Calibration is fitted on out-of-fold predictions *within the training fold* (I-16), never on test rows.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from asebind.benchmark import metrics, splits
from asebind.model.classifier import SWAP_CLASSES, BindingModel, encode
from asebind.model.features import (
    ANCESTRAL_FEATURES,
    CONSERVATION_FEATURES,
    FEATURES,
    OTHER_FEATURES,
    swap,
)

ESCORE_FEATURES = [f for f in FEATURES if f.startswith(("e_", "d_e_")) or f == "has_pbm"]
PWM_FEATURES = [f for f in FEATURES if f not in ESCORE_FEATURES]
# optional feature sets added to the base model by name: model "asebind+oth" = FEATURES + OTHER_FEATURES
FEATURE_SETS: dict[str, list[str]] = {
    "oth": OTHER_FEATURES,
    "anc": ANCESTRAL_FEATURES,
    "cons": CONSERVATION_FEATURES,
}
ALL_FEATURES = FEATURES + [f for s in FEATURE_SETS.values() for f in s]
MODELS = ("pwm_delta_lr", "hgb", "asebind", "asebind_pwm_only")
SPLITS = ("by_snp", "by_chrom", "by_tf")
BINS = [-np.inf, 2.0, 3.0, 4.0, np.inf]
BIN_LABELS = ["<2", "2-3", "3-4", ">=4"]


def oof_calibrated(
    X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, features: list[str], seed: int, inner: int = 3
) -> BindingModel:
    """Fit on all rows; calibrate on out-of-fold raw predictions (grouped by ``groups``)."""
    raw = np.zeros((len(y), 3))
    for tr, te in GroupKFold(n_splits=inner).split(X, groups=groups):
        m = BindingModel(seed=seed, features=features).fit(X.iloc[tr], y[tr])
        raw[te] = m.predict_raw(X.iloc[te])
    final = BindingModel(seed=seed, features=features).fit(X, y)
    final.calibrator.fit(raw, y)
    return final


class _Sk:
    """Plain one-order sklearn model on a feature subset (NaN -> 0 for the linear model)."""

    def __init__(self, est, features: list[str], fill: bool) -> None:
        self.est, self.features, self.fill = est, features, fill

    def _x(self, X: pd.DataFrame) -> np.ndarray:
        a = X[self.features].to_numpy(float)
        if self.fill:
            return np.nan_to_num(a)
        return np.where(np.isnan(a).all(0), 0.0, a) if len(a) else a

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> _Sk:
        self.est.fit(self._x(X), y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.est.predict_proba(self._x(X))


def fit_model(name: str, X: pd.DataFrame, y: np.ndarray, snp: np.ndarray, seed: int):
    if name == "pwm_delta_lr":
        est = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
        return _Sk(est, ["d_lp", "lp_best", "d_site_bits"], fill=True).fit(X, y)
    if name == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier

        est = HistGradientBoostingClassifier(random_state=seed, **BindingModel().params)
        return _Sk(est, list(FEATURES), fill=False).fit(X, y)
    if name == "asebind":
        return oof_calibrated(X, y, snp, list(FEATURES), seed)
    if name == "asebind_pwm_only":
        return oof_calibrated(X, y, snp, PWM_FEATURES, seed)
    if name.startswith("asebind+"):
        return oof_calibrated(X, y, snp, model_features(name), seed)
    raise ValueError(f"unknown model {name!r}")


def model_features(name: str) -> list[str]:
    """Features of model ``asebind+<set>[+<set>...]`` (sets from FEATURE_SETS)."""
    feats = list(FEATURES)
    for s in name.split("+")[1:]:
        if s not in FEATURE_SETS:
            raise ValueError(f"unknown feature set {s!r} in {name!r}; choose from {sorted(FEATURE_SETS)}")
        feats += FEATURE_SETS[s]
    return feats


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error, averaged over the three one-vs-rest probabilities."""
    out = []
    for c in range(3):
        q, t = p[:, c], (y == c).astype(float)
        edges = np.linspace(0, 1, bins + 1)
        b = np.clip(np.digitize(q, edges) - 1, 0, bins - 1)
        e = sum(
            abs(q[b == i].mean() - t[b == i].mean()) * (b == i).mean() for i in range(bins) if (b == i).any()
        )
        out.append(e)
    return float(np.mean(out))


def reliability(y: np.ndarray, p: np.ndarray, bins: int = 10) -> pd.DataFrame:
    rows = []
    edges = np.linspace(0, 1, bins + 1)
    for c, lab in enumerate(("gained", "lost", "none")):
        b = np.clip(np.digitize(p[:, c], edges) - 1, 0, bins - 1)
        for i in range(bins):
            m = b == i
            if m.any():
                rows.append(
                    {
                        "class": lab,
                        "bin": i,
                        "n": int(m.sum()),
                        "mean_p": p[m, c].mean(),
                        "observed": (y[m] == c).mean(),
                    }
                )
    return pd.DataFrame(rows)


def eval_units(
    data: pd.DataFrame,
    model_names: Sequence[str] = MODELS,
    split_names: Sequence[str] = SPLITS,
    seeds: Sequence[int] = (0,),
    k: int = 5,
) -> list[tuple[str, int, np.ndarray, np.ndarray, str]]:
    """Every (split, fold, model) unit in a fixed order; unit i is array task i on the cluster."""
    return [
        (split, fold, tr, te, name)
        for split, fold, tr, te in splits.make_splits(data, split_names, k=k, seeds=seeds)
        for name in model_names
    ]


def _part(out: Path, split: str, fold: int, name: str) -> tuple[Path, Path]:
    stem = out / "parts" / f"{split}__{fold}__{name}"
    return stem.with_name(stem.name + ".folds.tsv"), stem.with_name(stem.name + ".pred.tsv.gz")


def _run_unit(data, X, Xs, y, snp, strength, unit, out: Path, log) -> None:
    split, fold, tr, te, name = unit
    fpath, ppath = _part(out, split, fold, name)
    fpath.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    m = fit_model(name, X.iloc[tr], y[tr], snp[tr], seed=fold)
    p = m.predict_proba(X.iloc[te])
    ps = m.predict_proba(Xs.iloc[te])
    s = metrics.scores(y[te], p)
    s["flip_rate"] = metrics.flip_rate(p, ps)
    s["antisym_max_err"] = float(np.abs(p - ps[:, SWAP_CLASSES]).max())
    s["ece"] = ece(y[te], p)
    secs = round(time.time() - t0, 1)
    log(
        f"{split:9} fold {fold:<4} {name:17} bal {s['balanced_accuracy']:.3f} macroAUC "
        f"{s['macro_auc']:.3f} gain/loss AUC {s['gain_vs_loss_auc']:.3f} flip {s['flip_rate']:.3f} "
        f"ECE {s['ece']:.3f} ({secs}s)"
    )
    pred = pd.DataFrame(
        {
            "split": split,
            "fold": fold,
            "model": name,
            "row": data.index[te],
            "tf": data["tf"].to_numpy()[te],
            "strength": strength[te],
            "has_pbm": X["has_pbm"].to_numpy()[te],
            "y": y[te],
            "p_gained": p[:, 0],
            "p_lost": p[:, 1],
            "p_none": p[:, 2],
        }
    )
    # predictions first, the one-row fold table last: its presence marks the unit as done
    tmp = ppath.with_name(ppath.name + ".tmp")
    pred.to_csv(tmp, sep="\t", index=False, float_format="%.4g", compression="gzip")
    tmp.replace(ppath)
    tmp = fpath.with_name(fpath.name + ".tmp")
    pd.DataFrame([{"model": name, "split": split, "fold": fold, **s, "seconds": secs}]).to_csv(
        tmp, sep="\t", index=False, float_format="%.6g"
    )
    tmp.replace(fpath)


def evaluate(
    data: pd.DataFrame,
    out: Path,
    model_names: Sequence[str] = MODELS,
    split_names: Sequence[str] = SPLITS,
    seeds: Sequence[int] = (0,),
    k: int = 5,
    log: Callable[[str], None] = print,
    task: int | None = None,
    merge_only: bool = False,
) -> dict[str, Path]:
    """Run the units not yet in ``out/parts`` (only unit ``task`` when given), then merge them.

    With ``task`` set nothing is merged; with ``merge_only`` nothing is run and a missing unit is an error.
    """
    out.mkdir(parents=True, exist_ok=True)
    X = data[[f for f in ALL_FEATURES if f in data]].astype(float)
    Xs = swap(X)
    y = encode(data["label"])
    snp = data["snp"].to_numpy()
    strength = pd.cut(X["lp_best"].fillna(0), BINS, labels=BIN_LABELS, right=False).astype(str).to_numpy()
    units = eval_units(data, model_names, split_names, seeds, k)
    if task is not None and not 0 <= task < len(units):
        raise ValueError(f"task {task} out of range: {len(units)} units")
    todo = units if task is None else [units[task]]
    if not merge_only:
        for u in todo:
            if _part(out, u[0], u[1], u[4])[0].exists():
                log(f"{u[0]:9} fold {u[1]:<4} {u[4]:17} done earlier")
                continue
            _run_unit(data, X, Xs, y, snp, strength, u, out, log)
    if task is not None:
        return {}
    missing = [f"{u[0]}/{u[1]}/{u[4]}" for u in units if not _part(out, u[0], u[1], u[4])[0].exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} of {len(units)} units not run yet: {', '.join(missing[:5])}")
    folds = pd.concat(
        [pd.read_csv(_part(out, u[0], u[1], u[4])[0], sep="\t") for u in units], ignore_index=True
    )
    pred = pd.concat(
        [pd.read_csv(_part(out, u[0], u[1], u[4])[1], sep="\t") for u in units], ignore_index=True
    )
    g = folds.groupby(["split", "model"], sort=False)
    mcols = [c for c in folds.columns if c not in ("model", "split", "fold", "seconds")]
    summary = pd.concat(
        [
            g.size().rename("folds"),
            g[mcols].mean().add_suffix("_mean"),
            g[mcols].std(ddof=1).add_suffix("_sd"),
        ],
        axis=1,
    ).reset_index()
    strat = _grouped_scores(pred, ["split", "model", "strength"])
    tier = _grouped_scores(pred, ["split", "model", "has_pbm"])
    per_tf = _grouped_scores(pred, ["split", "model", "tf"], min_n=100)
    rel = pd.concat(
        [
            reliability(d["y"].to_numpy(), d[["p_gained", "p_lost", "p_none"]].to_numpy()).assign(
                split=s, model=m
            )
            for (s, m), d in pred.groupby(["split", "model"], sort=False)
        ]
    )
    paths = {
        "folds": out / "phase3_folds.tsv",
        "summary": out / "phase3_summary.tsv",
        "by_site_strength": out / "phase3_by_site_strength.tsv",
        "by_tier": out / "phase3_by_tier.tsv",
        "per_tf": out / "phase3_per_tf.tsv",
        "reliability": out / "phase3_reliability.tsv",
        "predictions": out / "phase3_predictions.tsv.gz",
    }
    for key, df in (
        ("folds", folds),
        ("summary", summary),
        ("by_site_strength", strat),
        ("by_tier", tier),
        ("per_tf", per_tf),
        ("reliability", rel),
    ):
        df.to_csv(paths[key], sep="\t", index=False, float_format="%.5g")
    pred.to_csv(paths["predictions"], sep="\t", index=False, float_format="%.4g")
    return paths


def _grouped_scores(pred: pd.DataFrame, by: list[str], min_n: int = 0) -> pd.DataFrame:
    rows = []
    for key, d in pred.groupby(by, sort=False):
        if len(d) < min_n:
            continue
        y = d["y"].to_numpy()
        p = d[["p_gained", "p_lost", "p_none"]].to_numpy()
        cnt = np.bincount(y, minlength=3)
        rows.append(
            {
                **dict(zip(by, key, strict=True)),
                "n_gained": cnt[0],
                "n_lost": cnt[1],
                "n_none": cnt[2],
                **metrics.scores(y, p),
                "ece": ece(y, p),
            }
        )
    return pd.DataFrame(rows)


def train_final(
    data: pd.DataFrame, path: Path, seed: int = 0, info: dict | None = None, model: str = "asebind"
) -> Path:
    feats = list(FEATURES) if model == "asebind" else model_features(model)
    X = data[feats].astype(float)
    y = encode(data["label"])
    m = oof_calibrated(X, y, data["snp"].to_numpy(), feats, seed, inner=5)
    m.info = {
        "trained_rows": len(y),
        "class_counts": {lab: int((y == i).sum()) for i, lab in enumerate(("gained", "lost", "none"))},
        "tfs": sorted(data["tf"].unique().tolist()),
        "model": model,
        **(info or {}),
    }
    p = m.save(path)
    (path.parent / "training_info.json").write_text(json.dumps(m.info, indent=2, default=str) + "\n")
    return p
