"""Real-data test of I-36: haplotype binding score vs Geuvadis ASE (person x eQTL gene units).

Reads asebind predictions, haplotypes.tsv and ase_units.tsv; writes to OUT:
  i36_summary.tsv      agreement for all units and by |score| quartile; permutation null for Spearman
  i36_units.tsv        per-unit score and ASE
  i36_lead_control.tsv the positive control (lead eQTL allele direction) summarised the same way
TF roles: none given (every TF counted as an activator), as stated in the outputs.
Usage: python -I analyze_ase.py PREDICTIONS HAPLOTYPES ASE_UNITS LEAD_CONTROL OUT [--alpha 1e-3] [--perm 200]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from asebind import haplotype as H


def agreement(score: pd.Series, ase: pd.Series, p: pd.Series, alpha: float) -> dict:
    """Spearman (all units) and direction agreement (units with score != 0 and ASE P < alpha)."""
    r = stats.spearmanr(score, ase).statistic if len(score) > 2 else np.nan
    t = (score != 0) & (p < alpha) & (ase != 0)
    k = int((np.sign(score[t]) == np.sign(ase[t])).sum())
    n = int(t.sum())
    return {
        "units": len(score),
        "spearman": r,
        "units_direction_test": n,
        "direction_agree": k / n if n else np.nan,
        "binomial_p": stats.binomtest(k, n, 0.5).pvalue if n else np.nan,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    for x in ("predictions", "haplotypes", "ase_units", "lead_control", "out"):
        ap.add_argument(x)
    ap.add_argument("--alpha", type=float, default=1e-3)
    ap.add_argument("--perm", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-units", type=int, default=5000)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pred = pd.read_csv(
        a.predictions,
        sep="\t",
        usecols=["id", "tf", "base_allele", "effect_allele", "p_gained", "p_lost", "p_none"],
    )
    hap = pd.read_csv(a.haplotypes, sep="\t")
    ase = pd.read_csv(a.ase_units, sep="\t")
    # units in batches: one join of all haplotype rows with every TF's prediction does not fit in memory, and a
    # unit's score depends only on its own rows, so batching gives the same result
    batches = np.array_split(hap["unit"].unique(), max(1, hap["unit"].nunique() // a.batch_units))
    sc_parts, skip_parts = [], []
    for i, units_b in enumerate(batches):
        contrib, skipped_b = H.contributions(pred, hap[hap["unit"].isin(set(units_b))])
        sc_parts.append(H.scores(contrib))
        skip_parts.append(skipped_b)
        print(f"batch {i + 1}/{len(batches)}", flush=True)
    sc = pd.concat(sc_parts, ignore_index=True)
    skipped = pd.concat(skip_parts, ignore_index=True)
    units, _ = H.compare(sc, ase, alpha=a.alpha)
    units.to_csv(out / "i36_units.tsv", sep="\t", index=False, float_format="%.6g")

    rows = []
    for label, col in (
        ("all TFs (sum of P(gain) - P(loss))", "score"),
        ("sites with |P(gain) - P(loss)| >= 0.1", "score_filtered"),
        ("called sites only", "score_called"),
    ):
        rows.append(
            {
                "set": "all units",
                "score": label,
                **agreement(units[col], units["ase_log2_ratio"], units["p_value"], a.alpha),
            }
        )
        q = pd.qcut(
            units["score"].abs().rank(method="first"),
            4,
            labels=["Q1 (smallest |score|)", "Q2", "Q3", "Q4 (largest |score|)"],
        )
        if col == "score":
            for lab, d in units.groupby(q, observed=True):
                rows.append(
                    {
                        "set": f"|score| {lab}",
                        "score": label,
                        **agreement(d[col], d["ase_log2_ratio"], d["p_value"], a.alpha),
                    }
                )
    rng = np.random.default_rng(a.seed)
    null = [
        stats.spearmanr(rng.permutation(units["score"].to_numpy()), units["ase_log2_ratio"]).statistic
        for _ in range(a.perm)
    ]
    obs = rows[0]["spearman"]
    rows.append(
        {
            "set": "permutation null (scores shuffled)",
            "score": f"{a.perm} permutations",
            "spearman": float(np.mean(null)),
            "permutation_p": (1 + sum(abs(x) >= abs(obs) for x in null)) / (1 + a.perm),
        }
    )
    lc = pd.read_csv(a.lead_control, sep="\t")
    rows.append(
        {
            "set": "positive control: lead eQTL allele",
            "score": "sign of the eQTL effect",
            **agreement(lc["predicted"], lc["log2_ratio"], lc["p_value"], a.alpha),
        }
    )
    s = pd.DataFrame(rows)
    s["tf_roles"] = "none given: all TFs counted as activators"
    s["skipped_variants"] = skipped["id"].nunique()
    s.to_csv(out / "i36_summary.tsv", sep="\t", index=False, float_format="%.6g")
    print(s.drop(columns=["tf_roles"]).to_string())
    print("I36DONE")


if __name__ == "__main__":
    main()
