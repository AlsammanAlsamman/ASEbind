"""Real-data test of I-37 (and a single-variant MPRA check): Tewhey 2016 LCL MPRA vs ASEbind.

1. emVars called from the GEO counts (asebind.mpra.skew): LCL RNA replicates (NA12878, NA19239) vs plasmid;
   A/B oligo pairs per variant and orientation. The allele labels A/B are not mapped to REF/ALT (the journal tables
   are not open access), so only direction-free questions are asked.
2. Single variant: does ASEbind's binding-effect score separate emVars from other active tested variants?
   score s = max over TFs of 1 - P(none) (probability that some TF's binding changes).
3. Fine-mapping (I-37): loci = Geuvadis eQTL genes; per tested variant a Wakefield ABF from its EUR373
   association (n = 373); PIP with a flat prior vs PIP with prior proportional to exp(lam x s), lam chosen by
   leave-one-chromosome-out; held-out metrics; bootstrap over loci for the difference.
Outputs in OUT: mpra_emvars.tsv, i37_variants.tsv, i37_summary.tsv, i37_lambda.tsv.
Usage: python -I tewhey_finemap.py TEWHEY_DIR PREP_DIR PREDICTIONS OUT [--boot 1000]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from asebind import finemap as FM
from asebind import mpra

LAMS = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]


def pairs_from_names(names: pd.Series) -> pd.DataFrame:
    parts = names.str.split("_")
    d = pd.DataFrame(
        {
            "oligo": names,
            "variant": parts.str[0],
            "allele": parts.str[-1],
            "orientation": np.where(parts.str.len() == 3, "RC", "fwd"),
        }
    )
    d = d[d["variant"].str.startswith("rs") & d["allele"].isin(["A", "B"]) & parts.str.len().isin([2, 3])]
    w = d.pivot_table(index=["variant", "orientation"], columns="allele", values="oligo", aggfunc="first")
    w = w.dropna().reset_index().rename(columns={"A": "oligo1", "B": "oligo2"})
    return w


def main() -> None:
    ap = argparse.ArgumentParser()
    for x in ("tewhey", "prep", "predictions", "out"):
        ap.add_argument(x)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    counts = pd.read_csv(Path(a.tewhey) / "GSE75661_79k_collapsed_counts.txt.gz", sep="\t", index_col="Oligo")
    plasmid = [c for c in counts.columns if c.startswith("Plasmid")]
    rna = [c for c in counts.columns if c.startswith(("NA12878", "NA19239"))]
    em = mpra.skew(counts, pairs_from_names(pd.Series(counts.index)), plasmid, rna)
    em.to_csv(out / "mpra_emvars.tsv", sep="\t", index=False, float_format="%.6g")
    print(f"tested {len(em)}; active {int(em['active'].sum())}; emVars {int(em['emvar'].sum())}", flush=True)

    mv = pd.read_csv(Path(a.prep) / "mpra_variants.tsv", sep="\t", dtype={"chrom": str})
    pred = pd.read_csv(a.predictions, sep="\t", usecols=["id", "tf", "p_none"])
    s = (1 - pred.groupby("id")["p_none"].min()).rename("score")
    d = (
        em[em["active"]]
        .rename(columns={"variant": "rsid"})
        .merge(mv, on="rsid")
        .merge(s, left_on="id", right_index=True)
    )
    d["locus"] = d["gene"]
    d["z"] = FM.z_from_p(d["pvalue"], d["rvalue"])
    d["log_abf"] = FM.log_abf(d["z"], n=373)
    print(f"active variants with an eQTL and a score: {len(d)}; loci {d['locus'].nunique()}", flush=True)

    if d["emvar"].nunique() < 2:
        raise SystemExit("need both emVars and other active variants with scores")
    rows = [
        {
            "test": "single variant: emVar vs other active variants",
            "metric": "AUC of ASEbind score",
            "value": roc_auc_score(d["emvar"], d["score"]),
            "n": len(d),
        },
        {
            "test": "single variant: emVar vs other active variants",
            "metric": f"average precision (base rate {d['emvar'].mean():.3f})",
            "value": average_precision_score(d["emvar"], d["score"]),
            "n": len(d),
        },
    ]

    lam_med, table = FM.choose_lambda(d, LAMS)
    table.to_csv(out / "i37_lambda.tsv", sep="\t", index=False)
    lam_of = table.set_index("chrom")["lam"]
    d["pip_flat"] = FM.pip(d, 0.0)
    d["pip_asebind"] = np.nan
    for c, idx in d.groupby("chrom").groups.items():
        sub = d.loc[idx]
        d.loc[idx, "pip_asebind"] = FM.pip(sub, float(lam_of[c]))
    d.to_csv(out / "i37_variants.tsv", sep="\t", index=False, float_format="%.6g")
    m0, m1 = FM.rank_metrics(d, "pip_flat"), FM.rank_metrics(d, "pip_asebind")
    for k in ("top1", "recall_top3", "mean_pip_true", "auprc"):
        rows.append(
            {
                "test": "fine-mapping, held-out chromosomes",
                "metric": f"{k}: flat prior",
                "value": m0[k],
                "n": m0["loci"],
            }
        )
        rows.append(
            {
                "test": "fine-mapping, held-out chromosomes",
                "metric": f"{k}: ASEbind prior",
                "value": m1[k],
                "n": m1["loci"],
            }
        )
    # bootstrap over loci (loci with an emVar and >= 2 variants) for the auprc and top1 differences
    keep = d.groupby("locus")["emvar"].transform(lambda t: t.any() and len(t) >= 2).astype(bool)
    e = d[keep]
    loci = e["locus"].unique()
    rng = np.random.default_rng(a.seed)
    by = {k: g for k, g in e.groupby("locus")}
    diffs = {"auprc": [], "top1": []}
    for _ in range(a.boot):
        pick = rng.choice(loci, len(loci), replace=True)
        b = pd.concat([by[x].assign(locus=f"{x}#{i}") for i, x in enumerate(pick)])
        b0, b1 = FM.rank_metrics(b, "pip_flat"), FM.rank_metrics(b, "pip_asebind")
        for k in diffs:
            diffs[k].append(b1[k] - b0[k])
    for k, v in diffs.items():
        lo, hi = np.percentile(v, [2.5, 97.5])
        rows.append(
            {
                "test": "fine-mapping, held-out chromosomes",
                "metric": f"{k}: ASEbind - flat (95% CI {lo:.4f} to {hi:.4f})",
                "value": m1[k] - m0[k],
                "n": len(loci),
            }
        )
    rows.append(
        {
            "test": "fine-mapping",
            "metric": "median lam chosen (leave-one-chromosome-out)",
            "value": lam_med,
            "n": len(table),
        }
    )
    summ = pd.DataFrame(rows)
    summ.to_csv(out / "i37_summary.tsv", sep="\t", index=False, float_format="%.6g")
    print(summ.to_string())
    print("I37DONE")


if __name__ == "__main__":
    main()
