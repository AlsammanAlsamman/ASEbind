"""Metrics within bins of binding-site strength (best -log10 FIMO p over both alleles).

"none" rows mostly have weak or no motif hits (benchmarks/retest_v1/label_check.tsv), so a model can score well by
recognising "no site" instead of an allelic change. Within a strength bin that shortcut is gone.

Usage (cluster, next to the predictions): python benchmarks/stratify.py <Processed_ASB_data.csv> <results dir>
Writes <results dir>/results_by_site_strength.tsv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from asebind.benchmark import asbdata, metrics

BINS = [0.0, 2.0, 3.0, 4.0, np.inf]  # best -log10 p: <2 weak / 2-3 / 3-4 / >=4 strong
BIN_LABELS = ["<2", "2-3", "3-4", ">=4"]


def main(processed: str, results_dir: str) -> None:
    df = asbdata.read_processed(processed)
    best = -np.log10(np.minimum(df["p_ref"], df["p_alt"]).clip(lower=1e-300))
    strength = pd.Series(
        np.asarray(pd.cut(best, BINS, labels=BIN_LABELS, right=False)), index=df["id"].to_numpy()
    )
    strength = strength[~strength.index.duplicated()]
    pred = pd.read_csv(Path(results_dir) / "predictions.tsv.gz", sep="\t")
    pred["strength"] = pred["id"].map(strength)
    rows = []
    for (data, split, model, b), d in pred.groupby(
        ["data", "split", "model", "strength"], sort=False, observed=True
    ):
        y = d["y"].to_numpy()
        p = d[["p_gained", "p_lost", "p_none"]].to_numpy()
        counts = np.bincount(y, minlength=3)
        rows.append(
            {
                "data": data,
                "split": split,
                "model": model,
                "site_strength": b,
                "n_gained": counts[0],
                "n_lost": counts[1],
                "n_none": counts[2],
                **metrics.scores(y, p),
            }
        )
    out = pd.DataFrame(rows).sort_values(["data", "split", "model", "site_strength"])
    path = Path(results_dir) / "results_by_site_strength.tsv"
    out.to_csv(path, sep="\t", index=False, float_format="%.4g")
    print(f"wrote {path} ({len(out)} rows)")


if __name__ == "__main__":
    main(*sys.argv[1:3])
