"""Haplotype-level binding score and its comparison with allele-specific expression (I-36).

ASE measures the combined effect of every variant on one copy of a gene, so the binding side is summed over the
same copy. For each unit (a gene, or a gene in one person) and each variant on the copy of interest, the
calibrated change in binding of that copy is

    d = P(gain) - P(loss)    oriented to the allele the copy carries (antisymmetry: the other allele gives -d)

and the unit's score is the sum over variants and TFs of  sign(TF role) x distance weight x d.  TF role is +1 for
activators (more binding -> more expression) and -1 for repressors; TFs without a role count as activators and
are reported as such. Binding is not expression (I-20): the comparison reports concordance, never "validated".

Tables
  predictions  ``asebind predict`` output: id, tf, base_allele, effect_allele, p_gained, p_lost
  haplotypes   unit, id, copy_allele [, distance]   (allele on the copy of interest; distance to the TSS in bp)
  ase          unit and either log2_ratio (copy / other) or p_hat (copy share) [, p_value, ci_low, ci_high]
  tf_roles     tf, role (activator | repressor)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

ROLE_SIGN = {"activator": 1.0, "repressor": -1.0}


def _need(df: pd.DataFrame, cols: set[str], what: str) -> None:
    missing = cols - set(df.columns)
    if missing:
        raise ValueError(f"{what}: missing columns {sorted(missing)}")


def contributions(
    pred: pd.DataFrame,
    haplotypes: pd.DataFrame,
    tf_roles: pd.DataFrame | None = None,
    distance_scale: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One row per (unit, variant, TF) with its signed contribution, and the variants that could not be oriented."""
    _need(pred, {"id", "tf", "base_allele", "effect_allele", "p_gained", "p_lost"}, "predictions")
    _need(haplotypes, {"unit", "id", "copy_allele"}, "haplotypes")
    h = haplotypes.copy()
    h["copy_allele"] = h["copy_allele"].astype(str).str.upper()
    p = pred[["id", "tf", "base_allele", "effect_allele", "p_gained", "p_lost"]].copy()
    m = h.merge(p, on="id", how="left")
    no_pred = m["tf"].isna()
    eff = m["copy_allele"] == m["effect_allele"].astype(str).str.upper()
    base = m["copy_allele"] == m["base_allele"].astype(str).str.upper()
    bad = no_pred | ~(eff | base)
    m["reason"] = np.where(no_pred, "no prediction", "copy allele is neither base nor effect allele")
    skipped = m.loc[bad, ["unit", "id", "copy_allele", "reason"]].drop_duplicates()
    c = m.loc[~bad].copy()
    d = c["p_gained"] - c["p_lost"]
    c["d_copy"] = np.where(eff[~bad], d, -d)
    roles = {}
    if tf_roles is not None:
        _need(tf_roles, {"tf", "role"}, "tf_roles")
        roles = dict(zip(tf_roles["tf"].str.upper(), tf_roles["role"].str.lower(), strict=True))
    c["role"] = c["tf"].str.upper().map(roles).astype(object).fillna("activator (assumed)")
    c["role_sign"] = c["role"].map(lambda r: ROLE_SIGN.get(r.split(" ")[0], 1.0))
    if distance_scale and "distance" in c:
        c["weight"] = np.exp(-np.abs(c["distance"].astype(float)) / distance_scale)
    else:
        c["weight"] = 1.0
    c["contribution"] = c["role_sign"] * c["weight"] * c["d_copy"]
    keep = ["unit", "id", "tf", "copy_allele", "d_copy", "role", "weight", "contribution"]
    return c[keep].reset_index(drop=True), skipped.reset_index(drop=True)


def scores(contrib: pd.DataFrame, call_min_p: float = 0.5, min_abs_d: float = 0.1) -> pd.DataFrame:
    """Per unit: the summed score; the sum over sites with |d| >= ``min_abs_d`` (``score_filtered``: many TFs
    with near-zero d can add up to a sizeable sum that is noise); the sum over called sites; the strongest
    contributor."""
    rows = []
    for unit, g in contrib.groupby("unit", sort=False):
        top = g.loc[g["contribution"].abs().idxmax()]
        called = g[g["d_copy"].abs() >= call_min_p]
        clear = g[g["d_copy"].abs() >= min_abs_d]
        rows.append(
            {
                "unit": unit,
                "variants": g["id"].nunique(),
                "pairs": len(g),
                "score": g["contribution"].sum(),
                "score_filtered": clear["contribution"].sum(),
                "score_called": called["contribution"].sum(),
                "copy_gains": int((g["d_copy"] >= call_min_p).sum()),
                "copy_losses": int((g["d_copy"] <= -call_min_p).sum()),
                "top_variant": top["id"],
                "top_tf": top["tf"],
                "top_contribution": top["contribution"],
            }
        )
    return pd.DataFrame(rows)


def _ase_effect(ase: pd.DataFrame) -> pd.Series:
    if "log2_ratio" in ase:
        return ase["log2_ratio"].astype(float)
    if "p_hat" in ase:
        p = ase["p_hat"].astype(float).clip(1e-6, 1 - 1e-6)
        return np.log2(p / (1 - p))
    raise ValueError("ase: needs log2_ratio or p_hat")


def compare(
    sc: pd.DataFrame, ase: pd.DataFrame, min_score: float = 0.0, alpha: float = 0.05
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Join scores and ASE per unit; summary of agreement (Spearman over all units, sign concordance over units
    with |score| > ``min_score`` and, when ASE P values are given, P < ``alpha``)."""
    _need(ase, {"unit"}, "ase")
    a = ase.copy()
    a["ase_log2_ratio"] = _ase_effect(a)
    u = sc.merge(a, on="unit", how="inner")
    u["predicted"] = np.select([u["score"] > min_score, u["score"] < -min_score], ["up", "down"], "none")
    u["observed"] = np.where(u["ase_log2_ratio"] > 0, "up", np.where(u["ase_log2_ratio"] < 0, "down", "none"))
    sig = u["p_value"] < alpha if "p_value" in u else pd.Series(True, index=u.index)
    u["ase_significant"] = sig.to_numpy()
    both = (u["predicted"] != "none") & (u["observed"] != "none")
    u["concordant"] = pd.Series(u["predicted"] == u["observed"], dtype="boolean").where(both)
    rows = [{"what": "units with ASE and a score", "value": len(u)}]
    if len(u) >= 3:
        r = stats.spearmanr(u["score"], u["ase_log2_ratio"])
        rows += [
            {"what": "spearman score vs ASE log2 ratio", "value": r.statistic},
            {"what": "spearman p", "value": r.pvalue},
        ]
    t = u[(u["predicted"] != "none") & (u["observed"] != "none") & u["ase_significant"]]
    k = int((t["predicted"] == t["observed"]).sum())
    rows += [
        {"what": "units tested for direction", "value": len(t)},
        {"what": "direction concordant", "value": k},
    ]
    if len(t):
        rows += [
            {"what": "fraction concordant", "value": k / len(t)},
            {"what": "binomial p (vs 0.5)", "value": stats.binomtest(k, len(t), 0.5).pvalue},
        ]
    return u, pd.DataFrame(rows)
