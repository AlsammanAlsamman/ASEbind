"""Phase 3 checks (cluster). Writes <out>/phase3_checks.tsv and <out>/snpebot_rows_scored.tsv.gz.

1. Our PWM change (d_lp, HOCOMOCO v12 / JASPAR) vs ADASTRA's own motif annotation (PERFECTOS-APE, HOCOMOCO v12)
   on the labelled rows: Spearman correlation and sign agreement.
2. Our features on SNPeBoT's processed rows (hg19) vs their FIMO -log10 p (columns 49-50): correlation per allele
   and of the change ("our features reproduce theirs", PLAN 2b).
3. The final ASEbind model on SNPeBoT's gain/loss rows: gain-vs-loss AUC overall and by site strength. SNPeBoT's
   rows come from an earlier ADASTRA release, so this is a consistency check, not an independent test.

Usage: python benchmarks/phase3_checks.py <phase3 out dir> <Processed_ASB_data.csv>
Needs ASEBIND_RESOURCES__DIR (or the default) to point at the fetched resources and the trained model.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from asebind.benchmark import asbdata
from asebind.model import features as F
from asebind.model.classifier import BindingModel
from asebind.model.context import load_context
from asebind.resources.fetch import resource_file
from asebind.resources.genome import Fasta

BINS = [-np.inf, 2.0, 3.0, 4.0, np.inf]
BIN_LABELS = ["<2", "2-3", "3-4", ">=4"]


def _row(check: str, what: str, value: float, n: int) -> dict:
    return {"check": check, "what": what, "value": value, "n": n}


def adastra_check(feat: pd.DataFrame) -> list[dict]:
    d = feat.dropna(subset=["d_lp", "adastra_motif_lp_ref", "adastra_motif_lp_alt"])
    theirs = d["adastra_motif_lp_alt"] - d["adastra_motif_lp_ref"]
    rows = [
        _row(
            "adastra_motif",
            "spearman d_lp vs ADASTRA delta -log10 p",
            spearmanr(d["d_lp"], theirs)[0],
            len(d),
        )
    ]
    big = theirs.abs() >= 1
    rows.append(
        _row(
            "adastra_motif",
            "sign agreement where |ADASTRA delta| >= 1",
            float((np.sign(d.loc[big, "d_lp"]) == np.sign(theirs[big])).mean()),
            int(big.sum()),
        )
    )
    asb = d[d["label"] != "none"]
    t = np.where(asb["label"] == "gained", 1, -1)
    for name, v in (
        ("ours (d_lp)", asb["d_lp"]),
        ("ADASTRA annotation", asb["adastra_motif_lp_alt"] - asb["adastra_motif_lp_ref"]),
    ):
        ok = v.abs() >= 1
        rows.append(
            _row(
                "asb_concordance",
                f"sign agrees with ASB direction, |delta| >= 1: {name}",
                float((np.sign(v[ok]) == t[ok.to_numpy()]).mean()),
                int(ok.sum()),
            )
        )
    return rows


def snpebot_check(processed: str, root: Path, out: Path) -> list[dict]:
    df = asbdata.read_processed(processed)
    ctx = load_context(root)
    df = df[df["tf"].isin(ctx.motifs)].reset_index(drop=True)
    with Fasta(resource_file("hg19", root, "*.fa")) as g:
        seqs, match = F.flanks(g, df)
    df, seqs = df[match].reset_index(drop=True), [s for s, m in zip(seqs, match, strict=True) if m]
    X = F.build(df, seqs, ctx, workers=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    their_r = -np.log10(df["p_ref"].clip(lower=1e-300))
    their_a = -np.log10(df["p_alt"].clip(lower=1e-300))
    rows = [
        _row("snpebot_features", "rows with our motif and matching hg19 ref", float(match.mean()), len(df)),
        _row(
            "snpebot_features",
            "spearman lp_ref vs their -log10 p_ref",
            spearmanr(X["lp_ref"], their_r)[0],
            len(df),
        ),
        _row(
            "snpebot_features",
            "spearman lp_alt vs their -log10 p_alt",
            spearmanr(X["lp_alt"], their_a)[0],
            len(df),
        ),
        _row(
            "snpebot_features",
            "spearman d_lp vs their delta",
            spearmanr(X["d_lp"], their_a - their_r)[0],
            len(df),
        ),
    ]
    model = BindingModel.load(root / "models" / "asebind-v1" / "model.joblib")
    p = model.predict_proba(X)
    scored = df[["id", "tf", "label"]].assign(
        p_gained=p[:, 0], p_lost=p[:, 1], p_none=p[:, 2], lp_best=X["lp_best"]
    )
    scored.to_csv(out / "snpebot_rows_scored.tsv.gz", sep="\t", index=False, float_format="%.4g")
    gl = scored[scored["label"] != "none"]
    score = gl["p_gained"] - gl["p_lost"]
    rows.append(
        _row("snpebot_model", "gain-vs-loss AUC, all", roc_auc_score(gl["label"] == "gained", score), len(gl))
    )
    strength = pd.cut(gl["lp_best"].fillna(0), BINS, labels=BIN_LABELS, right=False)
    for b in BIN_LABELS:
        m = (strength == b).to_numpy()
        if m.sum() > 50 and gl["label"][m].nunique() == 2:
            rows.append(
                _row(
                    "snpebot_model",
                    f"gain-vs-loss AUC, best -log10 p {b}",
                    roc_auc_score(gl["label"][m] == "gained", score[m]),
                    int(m.sum()),
                )
            )
    return rows


def main(outdir: str, processed: str) -> None:
    out = Path(outdir)
    root = Path(os.path.expanduser(os.environ.get("ASEBIND_RESOURCES__DIR", "~/.cache/asebind")))
    feat = pd.read_csv(out / "features.tsv.gz", sep="\t", dtype={"chrom": str})
    rows = adastra_check(feat) + snpebot_check(processed, root, out)
    res = pd.DataFrame(rows)
    res.to_csv(out / "phase3_checks.tsv", sep="\t", index=False, float_format="%.4g")
    print(res.to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:3])
