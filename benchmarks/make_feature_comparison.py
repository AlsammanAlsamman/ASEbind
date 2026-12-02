"""Compare the optional feature sets (I-35 oth, I-32 anc, I-31 cons) with the ASEbind baseline, fold by fold.

Reads the merged evaluation (phase3_folds.tsv) and the ancestral-allele check (ancestral_bias_check.tsv) and writes
  feature_comparison.tsv   per split x model: means, paired difference vs asebind and vs hgb, folds improved
  ancestral_split.tsv      gain-vs-loss AUC within rows where ref is ancestral / alt is ancestral
  ancestral_label_rates.tsv label rates by ancestral status, and the derived-allele (D) and reference (B) offsets
Usage: python -I make_feature_comparison.py RESULTS_DIR
"""

import sys
from pathlib import Path

import pandas as pd

METRICS = ["gain_vs_loss_auc", "macro_auc", "balanced_accuracy", "log_loss", "ece"]
LOWER_BETTER = {"log_loss", "ece"}
BASE = "asebind"


def main(d: str) -> None:
    d = Path(d)
    f = pd.read_csv(d / "phase3_folds.tsv", sep="\t")
    rows = []
    for (split, model), g in f.groupby(["split", "model"], sort=False):
        r = {"split": split, "model": model, "folds": len(g)}
        for ref in (BASE, "hgb"):
            b = f[(f.split == split) & (f.model == ref)].set_index("fold")
            m = g.set_index("fold")
            for k in METRICS:
                diff = m[k] - b.loc[m.index, k]
                r[f"{k}_mean"] = m[k].mean()
                r[f"{k}_vs_{ref}"] = diff.mean()
                better = diff < 0 if k in LOWER_BETTER else diff > 0
                r[f"{k}_folds_better_than_{ref}"] = int(better.sum())
        rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(d / "feature_comparison.tsv", sep="\t", index=False, float_format="%.5g")

    c = pd.read_csv(d / "ancestral_bias_check.tsv", sep="\t")
    auc = c[c.table == "gain_vs_loss_auc"].pivot_table(
        index=["split", "model"], columns="group", values="auc"
    )
    auc.reset_index().to_csv(d / "ancestral_split.tsv", sep="\t", index=False, float_format="%.5g")
    lr = c[c.table == "label_rate"][["group", "n", "frac_gained", "frac_lost", "frac_none"]].copy()
    lr["lost_minus_gained"] = lr.frac_lost - lr.frac_gained
    s = lr.set_index("group")["lost_minus_gained"]
    # lost - gained = B + D when alt is derived (ref ancestral), B - D when alt is ancestral
    extra = pd.DataFrame(
        [
            {
                "group": "derived_allele_offset_D",
                "lost_minus_gained": (s.ref_ancestral - s.alt_ancestral) / 2,
            },
            {"group": "reference_offset_B", "lost_minus_gained": (s.ref_ancestral + s.alt_ancestral) / 2},
        ]
    )
    pd.concat([lr, extra]).to_csv(d / "ancestral_label_rates.tsv", sep="\t", index=False, float_format="%.5g")
    cols = [
        "split",
        "model",
        "gain_vs_loss_auc_mean",
        "gain_vs_loss_auc_vs_asebind",
        "gain_vs_loss_auc_folds_better_than_asebind",
        "gain_vs_loss_auc_vs_hgb",
        "log_loss_vs_asebind",
    ]
    print(out[cols].round(4).to_string())
    print(auc.round(4).to_string())
    print(pd.concat([lr, extra]).round(4).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
