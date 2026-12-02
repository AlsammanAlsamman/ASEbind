"""Is the ancestral-allele gain (I-32) more than a reference-allele prior?

Label rates by ancestral status, and (if a predictions table is given) the gain-vs-loss AUC of each model within
rows where ref is ancestral and within rows where ref is derived. If anc_dir only adds a "ref preferred" prior,
it cannot help within a group (anc_dir is nearly constant there).

Usage: python -I check_ancestral_bias.py FEATURES.tsv.gz OUT.tsv [PREDICTIONS.tsv.gz]
"""

import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def main(features: str, out: str, preds: str | None = None) -> None:
    f = pd.read_csv(features, sep="\t", usecols=["label", "anc_dir"])
    f["anc"] = np.select([f["anc_dir"] > 0, f["anc_dir"] < 0], ["ref_ancestral", "alt_ancestral"], "unknown")
    rows = []
    for g, d in f.groupby("anc"):
        r = d["label"].value_counts(normalize=True)
        rows.append(
            {
                "table": "label_rate",
                "group": g,
                "model": "",
                "split": "",
                "n": len(d),
                **{f"frac_{k}": r.get(k, 0.0) for k in ("gained", "lost", "none")},
            }
        )
    if preds:
        p = pd.read_csv(preds, sep="\t")
        p["anc"] = f["anc"].to_numpy()[p["row"].to_numpy()]
        gl = p[p["y"].isin([0, 1])]  # LABELS order: 0 gained, 1 lost, 2 none
        for (split, model, g), d in gl.groupby(["split", "model", "anc"]):
            s = d["p_gained"] - d["p_lost"]
            rows.append(
                {
                    "table": "gain_vs_loss_auc",
                    "group": g,
                    "model": model,
                    "split": split,
                    "n": len(d),
                    "auc": roc_auc_score(d["y"] == 0, s),
                }
            )
    pd.DataFrame(rows).to_csv(out, sep="\t", index=False)
    print(pd.DataFrame(rows).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:])
