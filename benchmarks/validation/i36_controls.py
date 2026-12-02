"""Controls for the I-36 result (haplotype binding score vs Geuvadis ASE).

The raw agreement counts person x gene units as independent, but people share genes and haplotypes; and the model
has a ref/alt asymmetry (more 'lost' calls for one allele class) that could match residual reference bias in ASE.
Every agreement here is the fraction of units (ASE P < alpha, score != 0) whose ASE direction matches the score's,
with a 95% CI from a bootstrap over GENES.

Rows:
  all units                                   the headline, now with a gene-level CI
  allele baseline: ref-carrying copy higher   sign(#REF - #ALT alleles on the copy at the scored variants): what a
                                              score that only knows which alleles are ref would get
  score vs baseline disagree                  units where ASEbind and the baseline point in opposite directions:
                                              does the ASE follow ASEbind?
  baseline = 0 (equal ref and alt)            ASEbind where the allele baseline says nothing
  lead eQTL homozygous                        units where the lead eQTL cannot explain the ASE
  score vs lead eQTL disagree                 lead-heterozygous units where ASEbind and the lead allele disagree
Usage: python -I i36_controls.py I36_UNITS HAPLOTYPES LEAD_CONTROL OUT_TSV [--alpha 1e-3] [--boot 1000]
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd


def agree_ci(d: pd.DataFrame, pred: str, rng: np.random.Generator, boot: int) -> dict:
    t = d[(np.sign(d[pred]) != 0) & (np.sign(d["ase"]) != 0)]
    hit = (np.sign(t[pred]) == np.sign(t["ase"])).astype(float)
    if t.empty:
        return {"units": 0, "genes": 0, "agree": np.nan, "ci_low": np.nan, "ci_high": np.nan}
    g = (
        pd.DataFrame({"gene": t["gene"].to_numpy(), "hit": hit.to_numpy()})
        .groupby("gene")["hit"]
        .agg(["sum", "count"])
    )
    s, c = g["sum"].to_numpy(), g["count"].to_numpy()
    bs = []
    for _ in range(boot):
        i = rng.integers(0, len(g), len(g))
        bs.append(s[i].sum() / c[i].sum())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    genes_agree = float((s / c > 0.5).mean())
    return {
        "units": len(t),
        "genes": len(g),
        "agree": hit.mean(),
        "ci_low": lo,
        "ci_high": hi,
        "genes_majority_agree": genes_agree,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    for x in ("units", "haplotypes", "lead_control", "out"):
        ap.add_argument(x)
    ap.add_argument("--alpha", type=float, default=1e-3)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    u = pd.read_csv(a.units, sep="\t")
    u["gene"] = u["unit"].str.split(":").str[1]
    u = u.rename(columns={"ase_log2_ratio": "ase"})
    hap = pd.read_csv(a.haplotypes, sep="\t")
    ref = hap["id"].str.split(":").str[2]
    hap["b"] = np.where(hap["copy_allele"] == ref, 1, -1)
    u = u.merge(hap.groupby("unit")["b"].sum().rename("baseline"), on="unit", how="left")
    lc = pd.read_csv(a.lead_control, sep="\t")[["unit", "predicted"]].rename(columns={"predicted": "lead"})
    u = u.merge(lc, on="unit", how="left")
    s = u[u["p_value"] < a.alpha]

    rows = []
    for col in ("score", "score_filtered", "score_called"):
        sets = [
            ("all units", s, col),
            ("allele baseline: ref-carrying copy higher", s.assign(**{col: s["baseline"]}), col),
            ("score vs baseline disagree", s[np.sign(s[col]) * np.sign(s["baseline"]) < 0], col),
            ("baseline = 0 (equal ref and alt on the copy)", s[s["baseline"] == 0], col),
            ("lead eQTL homozygous", s[s["lead"].isna()], col),
            ("score vs lead eQTL disagree", s[np.sign(s[col]) * s["lead"] < 0], col),
        ]
        for name, d, c in sets:
            if name.startswith("allele baseline") and col != "score":
                continue
            rows.append(
                {
                    "score": col if not name.startswith("allele") else "baseline",
                    "set": name,
                    **agree_ci(d, c, rng, a.boot),
                }
            )
    r = pd.DataFrame(rows)
    r["alpha"] = a.alpha
    r.to_csv(a.out, sep="\t", index=False, float_format="%.4g")
    print(r.to_string())
    print("I36CTRLDONE")


if __name__ == "__main__":
    main()
