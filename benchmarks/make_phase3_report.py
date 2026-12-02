"""Write benchmarks/PHASE3_REPORT.md from the Phase 3 result tables. Every number comes from these files.

Usage: python benchmarks/make_phase3_report.py benchmarks/phase3_v1
Needs: phase3_summary.tsv, phase3_by_site_strength.tsv, phase3_by_tier.tsv, phase3_per_tf.tsv,
phase3_reliability.tsv, label_counts_per_tf.tsv, phase3_checks.tsv.
Sections from a local-only module are added when it is present (not with --public).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

SPLIT_TEXT = {
    "by_snp": "grouped by SNP",
    "by_chrom": "grouped by chromosome",
    "by_tf": "grouped by TF (unseen TFs)",
}
MODEL_TEXT = {
    "pwm_delta_lr": "LR on PWM change + site strength",
    "hgb": "Gradient boosting, one allele order, uncalibrated",
    "asebind": "ASEbind (antisymmetric, calibrated)",
    "asebind_pwm_only": "ASEbind, PWM features only",
}
BIN_ORDER = ["<2", "2-3", "3-4", ">=4"]


def f(x, nd: int = 3) -> str:
    return "NA" if pd.isna(x) else f"{x:.{nd}f}"


def pm(r: pd.Series, col: str) -> str:
    sd = r.get(f"{col}_sd")
    return f(r[f"{col}_mean"]) + ("" if pd.isna(sd) else f" ± {f(sd)}")


def table(df: pd.DataFrame, cols) -> str:
    head = "| " + " | ".join(h for h, _ in cols) + " |"
    sep = "|" + "|".join("---" for _ in cols) + "|"
    return "\n".join(
        [head, sep, *("| " + " | ".join(fn(r) for _, fn in cols) + " |" for _, r in df.iterrows())]
    )


def _model(r) -> str:
    return MODEL_TEXT.get(r["model"], r["model"])


FEATURE_TEXT = {
    "asebind": "ASEbind (baseline)",
    "hgb": "Gradient boosting (one allele order)",
    "asebind+oth": "+ other TFs' motifs (I-35)",
    "asebind+anc": "+ ancestral allele (I-32)",
    "asebind+cons": "+ conservation (I-31)",
    "asebind+oth+anc+cons": "+ all three",
}


def feature_sets(d: Path) -> list[str]:
    """Section 7 from benchmarks/phase3_features (make_feature_comparison.py); empty if not there."""
    if not (d / "feature_comparison.tsv").exists():
        return []
    c = pd.read_csv(d / "feature_comparison.tsv", sep="\t")
    c = c[c["model"].isin(FEATURE_TEXT)]
    a = pd.read_csv(d / "ancestral_split.tsv", sep="\t")
    a = a[a["model"].isin(FEATURE_TEXT)]
    lr = pd.read_csv(d / "ancestral_label_rates.tsv", sep="\t").set_index("group")
    out = [
        "## 7. Optional feature sets (I-35, I-32, I-31)",
        "",
        "Same rows, splits and folds as above, on `features_oth_anc_cons.tsv.gz`. Difference = mean of the paired "
        "per-fold differences from ASEbind; 'folds better' counts folds where the model beats ASEbind (of "
        f"{int(c['folds'].max())}).",
        "",
    ]
    for split, g in c.groupby("split", sort=False):
        out += [f"**{SPLIT_TEXT.get(split, split)}**", ""]
        out.append(
            table(
                g,
                [
                    ("Model", lambda r: FEATURE_TEXT[r["model"]]),
                    ("Gain vs loss AUC", lambda r: f(r["gain_vs_loss_auc_mean"])),
                    ("Difference", lambda r: f"{r['gain_vs_loss_auc_vs_asebind']:+.3f}"),
                    ("Folds better", lambda r: str(int(r["gain_vs_loss_auc_folds_better_than_asebind"]))),
                    ("Macro AUC", lambda r: f(r["macro_auc_mean"])),
                    ("Log loss difference", lambda r: f"{r['log_loss_vs_asebind']:+.4f}"),
                ],
            )
        )
        out.append("")
    out += [
        "**Ancestral allele check.** Label rates by which allele is ancestral (Ensembl EPO). 'lost - gained' "
        "is B + D when the alt allele is derived and B - D when it is ancestral, so D is the excess loss of "
        "derived alleles and B an offset against the alt allele whatever its age (reference-allele bias left "
        "in the labels).",
        "",
        table(
            lr.reset_index(),
            [
                ("Group", lambda r: r["group"]),
                ("n", lambda r: "" if pd.isna(r["n"]) else str(int(r["n"]))),
                ("Gained", lambda r: f(r["frac_gained"])),
                ("Lost", lambda r: f(r["frac_lost"])),
                ("Lost - gained", lambda r: f(r["lost_minus_gained"])),
            ],
        ),
        "",
        "Gain vs loss AUC within each group (within a group the ancestral feature is almost constant, so a "
        "feature that only adds a prior cannot help there):",
        "",
        table(
            a,
            [
                ("Split", lambda r: r["split"]),
                ("Model", lambda r: FEATURE_TEXT[r["model"]]),
                ("Ref ancestral", lambda r: f(r["ref_ancestral"])),
                ("Alt ancestral", lambda r: f(r["alt_ancestral"])),
                ("Unknown", lambda r: f(r["unknown"])),
            ],
        ),
        "",
    ]
    return out


def main(d: str, public: bool = False) -> None:
    """``public``: leave out sections from the local-only module (unpublished data)."""
    d = Path(d)
    summ = pd.read_csv(d / "phase3_summary.tsv", sep="\t")
    strat = pd.read_csv(d / "phase3_by_site_strength.tsv", sep="\t")
    tier = pd.read_csv(d / "phase3_by_tier.tsv", sep="\t")
    per_tf = pd.read_csv(d / "phase3_per_tf.tsv", sep="\t")
    counts = pd.read_csv(d / "label_counts_per_tf.tsv", sep="\t")
    checks = pd.read_csv(d / "phase3_checks.tsv", sep="\t")
    used = counts[counts["used"]]

    out = [
        "# Phase 3: the ASEbind binding model on ADASTRA labels",
        "",
        f"Generated by `benchmarks/make_phase3_report.py` from `{d.as_posix()}/`; every number below is read "
        "from those files.",
        "",
        "## Labels (ADASTRA Mabel v6.1, hg38)",
        "",
        f"- TF files {len(counts)}; with a motif in HOCOMOCO v12 / JASPAR 2024 {int(counts['has_motif'].sum())}; "
        f"used (motif and >= 20 ASBs) {len(used)}.",
        f"- Rows used: gained {int(used['gained'].sum())}, lost {int(used['lost'].sum())}, none "
        f"{int(used['none_used'].sum())} (of {int(used['none_available'].sum())} well-covered balanced SNPs "
        "available, subsampled to at most 2 per ASB per TF).",
        '- "none" = heterozygous SNPs inside the same TF\'s ChIP-seq data with >= 40 reads and no imbalance '
        "(both FDR >= 0.5): a real no-change class, unlike SNPeBoT's.",
        "",
        "## 1. All models x grouped splits (mean ± SD over 5 folds)",
        "",
    ]
    for split, text in SPLIT_TEXT.items():
        s = summ[summ["split"] == split]
        if s.empty:
            continue
        out += [f"### {text}", ""]
        out.append(
            table(
                s,
                [
                    ("Model", _model),
                    ("Balanced acc.", lambda r: pm(r, "balanced_accuracy")),
                    ("Macro AUC", lambda r: pm(r, "macro_auc")),
                    ("Gain vs loss AUC", lambda r: pm(r, "gain_vs_loss_auc")),
                    ("Log loss", lambda r: pm(r, "log_loss")),
                    ("ECE", lambda r: pm(r, "ece")),
                    ("Flip rate", lambda r: pm(r, "flip_rate")),
                    (
                        "Max antisymmetry error",
                        lambda r: (
                            f(r["antisym_max_err_mean"], 1)
                            if r["antisym_max_err_mean"] > 1e-6
                            else "0 (exact)"
                        ),
                    ),
                ],
            )
        )
        out.append("")

    out += ["## 2. Within site-strength bins (grouped by SNP; best -log10 p of our PWM scan)", ""]
    st = strat[strat["split"] == "by_snp"].copy()
    st["_b"] = st["strength"].map({b: i for i, b in enumerate(BIN_ORDER)})
    st["_m"] = st["model"].map({m: i for i, m in enumerate(MODEL_TEXT)})
    st = st.sort_values(["_m", "_b"])
    out.append(
        table(
            st,
            [
                ("Model", _model),
                ("Best -log10 p", lambda r: str(r["strength"])),
                ("n gain/loss/none", lambda r: f"{r['n_gained']}/{r['n_lost']}/{r['n_none']}"),
                ("Balanced acc.", lambda r: f(r["balanced_accuracy"])),
                ("Macro AUC", lambda r: f(r["macro_auc"])),
                ("Gain vs loss AUC", lambda r: f(r["gain_vs_loss_auc"])),
            ],
        )
    )
    out += ["", "## 3. Evidence tier (grouped by TF): TFs with PBM E-scores vs PWM only", ""]
    tt = tier[(tier["split"] == "by_tf") & tier["model"].isin(["asebind", "asebind_pwm_only"])]
    out.append(
        table(
            tt,
            [
                ("Model", _model),
                ("TF has PBM data", lambda r: "yes" if r["has_pbm"] == 1 else "no"),
                ("n", lambda r: str(int(r["n"]))),
                ("Balanced acc.", lambda r: f(r["balanced_accuracy"])),
                ("Gain vs loss AUC", lambda r: f(r["gain_vs_loss_auc"])),
                ("ECE", lambda r: f(r["ece"])),
            ],
        )
    )
    out += ["", "## 4. Checks", ""]
    out.append(
        table(
            checks,
            [
                ("Check", lambda r: r["check"]),
                ("What", lambda r: r["what"]),
                ("Value", lambda r: f(r["value"])),
                ("n", lambda r: str(int(r["n"]))),
            ],
        )
    )
    out.append("")

    if not public:
        try:  # local-only module, absent from the public repository
            from local_report_sections import sections
        except ImportError:
            sections = None
        if sections is not None:
            out += sections(table, f)
    out += ["## 6. Per TF (grouped by TF, ASEbind; TFs with >= 100 test rows, largest 40)", ""]
    pt = (
        per_tf[(per_tf["split"] == "by_tf") & (per_tf["model"] == "asebind")]
        .sort_values("n", ascending=False)
        .head(40)
    )
    out.append(
        table(
            pt,
            [
                ("TF", lambda r: r["tf"]),
                ("n", lambda r: str(int(r["n"]))),
                ("Balanced acc.", lambda r: f(r["balanced_accuracy"])),
                ("Gain vs loss AUC", lambda r: f(r["gain_vs_loss_auc"])),
            ],
        )
    )
    out += ["", *feature_sets(Path(__file__).parent / "phase3_features")]
    (Path(__file__).parent / "PHASE3_REPORT.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("wrote benchmarks/PHASE3_REPORT.md")


if __name__ == "__main__":
    main(sys.argv[1], public="--public" in sys.argv[2:])
