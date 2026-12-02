"""How do the three labels differ in the raw features? A "none" class that is separable by things unrelated to
an allelic change (e.g. no motif hit at all) would inflate every model's accuracy.

Usage: python benchmarks/label_check.py <Processed_ASB_data.csv> <out.tsv>
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from asebind.benchmark import asbdata
from asebind.benchmark.features import delta_escore, delta_motif


def main(processed: str, out: str) -> None:
    df = asbdata.read_processed(processed)
    dm = delta_motif(df)[:, 0]
    de = delta_escore(df)[:, 0]
    wr, wa = df[asbdata.W_REF].to_numpy(float), df[asbdata.W_ALT].to_numpy(float)
    lp_ref = -np.log10(df["p_ref"].clip(lower=1e-300))
    lp_alt = -np.log10(df["p_alt"].clip(lower=1e-300))
    feats = pd.DataFrame(
        {
            "label": df["label"],
            "delta_log10p_alt_minus_ref": dm,
            "abs_delta_log10p": np.abs(dm),
            "delta_max_escore": de,
            "abs_delta_max_escore": np.abs(de),
            "best_log10p_either": np.maximum(lp_ref, lp_alt),
            "max_escore_either": np.maximum(wr.max(1), wa.max(1)),
            "motif_change": df["motif_change"],
            "p_both_ge_0.05": ((df["p_ref"] >= 0.05) & (df["p_alt"] >= 0.05)).astype(float),
            "p_equal": (df["p_ref"] == df["p_alt"]).astype(float),
        }
    )
    rows = []
    for col in feats.columns[1:]:
        for lab, d in feats.groupby("label"):
            v = d[col]
            rows.append(
                {
                    "feature": col,
                    "label": lab,
                    "n": len(v),
                    "mean": v.mean(),
                    "median": v.median(),
                    "q25": v.quantile(0.25),
                    "q75": v.quantile(0.75),
                }
            )
    pd.DataFrame(rows).to_csv(out, sep="\t", index=False, float_format="%.4g")
    print(Path(out).read_text())


if __name__ == "__main__":
    main(*sys.argv[1:3])
