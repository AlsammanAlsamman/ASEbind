"""Allelic skew from MPRA counts (I-23, truth set for I-37).

Input: a counts table with one row per oligo (one allele of one variant in one orientation) and one column per
library: plasmid (DNA) replicates and RNA replicates. Libraries are scaled to counts per million.

  activity(oligo, rep) = log2(RNA cpm in rep + 1) - log2(mean plasmid cpm + 1)
  skew(pair, rep)      = activity(allele 2, rep) - activity(allele 1, rep)

A pair is tested when both alleles have a mean plasmid count >= ``min_plasmid``. It is *active* when the mean
activity of its two alleles is above 0 (one-sample t-test over replicates, BH FDR < ``active_fdr``), and an
*emVar* when it is active and its skew differs from 0 (t-test over replicates, BH FDR < ``skew_fdr``). With
several orientations of one variant the smallest skew P value is kept, times the number of orientations.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted P values (NaN kept)."""
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    q = p[ok]
    n = len(q)
    if n == 0:
        return out
    order = np.argsort(q)
    adj = q[order] * n / np.arange(1, n + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    res = np.empty(n)
    res[order] = np.clip(adj, 0, 1)
    out[ok] = res
    return out


def skew(
    counts: pd.DataFrame,
    pairs: pd.DataFrame,
    plasmid: list[str],
    rna: list[str],
    min_plasmid: float = 20.0,
    active_fdr: float = 0.01,
    skew_fdr: float = 0.1,
) -> pd.DataFrame:
    """``counts``: index = oligo id, columns include ``plasmid`` and ``rna``. ``pairs``: variant, orientation,
    oligo1, oligo2 (allele 1 and allele 2 of that variant in that orientation). One row per variant."""
    cpm = counts[plasmid + rna].div(counts[plasmid + rna].sum(axis=0), axis=1) * 1e6
    dna_mean = cpm[plasmid].mean(axis=1)
    act = np.log2(cpm[rna] + 1).sub(np.log2(dna_mean + 1), axis=0)
    raw_dna = counts[plasmid].mean(axis=1)
    rows = []
    for r in pairs.itertuples(index=False):
        if r.oligo1 not in counts.index or r.oligo2 not in counts.index:
            continue
        if min(raw_dna[r.oligo1], raw_dna[r.oligo2]) < min_plasmid:
            continue
        a1, a2 = act.loc[r.oligo1].to_numpy(), act.loc[r.oligo2].to_numpy()
        sk = a2 - a1
        mean_act = (a1 + a2) / 2
        rows.append(
            {
                "variant": r.variant,
                "orientation": r.orientation,
                "activity": mean_act.mean(),
                "p_active": stats.ttest_1samp(mean_act, 0, alternative="greater").pvalue,
                "log2_skew": sk.mean(),
                "p_skew": stats.ttest_1samp(sk, 0).pvalue if np.any(sk != sk[0]) else 1.0,
            }
        )
    o = pd.DataFrame(rows)
    if o.empty:
        return o
    g = o.groupby("variant")
    best = o.loc[g["p_skew"].idxmin()].set_index("variant")
    per = pd.DataFrame(
        {
            "orientations": g.size(),
            "activity": g["activity"].max(),
            "p_active": g["p_active"].min(),
            "log2_skew": best["log2_skew"],
            "p_skew": (best["p_skew"] * g.size()).clip(upper=1.0),
        }
    ).reset_index()
    per["fdr_active"] = bh(per["p_active"].to_numpy())
    per["active"] = per["fdr_active"] < active_fdr
    per["fdr_skew"] = np.nan
    a = per["active"].to_numpy()
    per.loc[a, "fdr_skew"] = bh(per.loc[a, "p_skew"].to_numpy())
    per["emvar"] = per["active"] & (per["fdr_skew"] < skew_fdr)
    return per
