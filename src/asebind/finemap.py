"""Single-causal-variant fine-mapping with an ASEbind prior (I-37).

Per locus, each variant's evidence is a Wakefield approximate Bayes factor from its association z score:

  ABF = sqrt(V / (V + W)) * exp(z^2 / 2 * W / (V + W)),  V = 1 / n  (standardised effect),  W = prior_sd^2

and its posterior inclusion probability (one causal variant per locus) is PIP = prior x ABF / sum(prior x ABF).
Without an annotation the prior is flat. With ASEbind it is  prior proportional to exp(lam x s),  s = the variant's
binding-effect score in [0, 1]. ``lam`` = 0 gives back plain fine-mapping.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import logsumexp


def z_from_p(p: np.ndarray, sign: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-300, 1.0)
    return np.sign(sign) * stats.norm.isf(p / 2)


def log_abf(z: np.ndarray, n: float, prior_sd: float = 0.15) -> np.ndarray:
    v, w = 1.0 / n, prior_sd**2
    return 0.5 * np.log(v / (v + w)) + (np.asarray(z, float) ** 2) / 2 * w / (v + w)


def pip(df: pd.DataFrame, lam: float = 0.0, locus: str = "locus", score: str = "score") -> np.ndarray:
    """PIP per row of ``df`` (columns: locus, log_abf, score)."""
    lw = df["log_abf"].to_numpy() + lam * df[score].fillna(0).to_numpy()
    out = np.empty(len(df))
    for _, idx in df.groupby(locus, sort=False).indices.items():
        out[idx] = np.exp(lw[idx] - logsumexp(lw[idx]))
    return out


def rank_metrics(df: pd.DataFrame, col: str, truth: str = "emvar", locus: str = "locus") -> dict:
    """Within-locus ranking of true variants by ``col`` (loci with >= 1 true and >= 2 variants).

    top1: fraction of loci whose highest-ranked variant is true; recall_top3: fraction of true variants ranked
    in their locus's top 3; mean_pip_true: mean value of ``col`` on true variants; auprc: pooled average
    precision of ``col`` over all variants of these loci."""
    from sklearn.metrics import average_precision_score

    keep = df.groupby(locus)[truth].transform(lambda t: t.any() and len(t) >= 2)
    d = df[keep.astype(bool)].copy()
    if d.empty:
        return {
            "loci": 0,
            "variants": 0,
            "true_variants": 0,
            "top1": np.nan,
            "recall_top3": np.nan,
            "mean_pip_true": np.nan,
            "auprc": np.nan,
        }
    d["_rank"] = d.groupby(locus)[col].rank(ascending=False, method="first")
    top = d[d["_rank"] == 1]
    t = d[d[truth]]
    return {
        "loci": d[locus].nunique(),
        "variants": len(d),
        "true_variants": int(d[truth].sum()),
        "top1": float(top[truth].mean()),
        "recall_top3": float((t["_rank"] <= 3).mean()),
        "mean_pip_true": float(t[col].mean()),
        "auprc": float(average_precision_score(d[truth], d[col])),
    }


def choose_lambda(
    df: pd.DataFrame, lams: list[float], fold: str = "chrom", metric: str = "auprc", **kw
) -> tuple[float, pd.DataFrame]:
    """Leave-one-fold-out choice of lam: for each fold, the lam in ``lams`` that is best on the other folds.
    Returns the median choice and the per-fold table (score each fold with its own lam for held-out results)."""
    rows = []
    for f in sorted(df[fold].unique()):
        train = df[df[fold] != f]
        best = max(
            lams,
            key=lambda lam: np.nan_to_num(rank_metrics(train.assign(_p=pip(train, lam, **kw)), "_p")[metric]),
        )
        rows.append({fold: f, "lam": best})
    return float(pd.DataFrame(rows)["lam"].median()), pd.DataFrame(rows)
