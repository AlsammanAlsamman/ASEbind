"""``asebind predict``: variants -> allele checks -> features per (variant, TF) -> calibrated P(gain/loss/none).

The effect allele is the risk allele when one is given (``direction`` = ``risk_vs_other``), else the alt allele.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from asebind.io.variants import build_check, check_alleles, read_variants
from asebind.model import features as F
from asebind.model.classifier import LABELS, BindingModel
from asebind.model.context import load_context, tier
from asebind.resources.genome import Fasta

CALL_MIN_P = 0.5  # a gain/loss call needs at least this calibrated probability


def add_model_features(
    model: BindingModel,
    X: pd.DataFrame,
    rows: pd.DataFrame,
    seqs: list[str],
    ctx,
    workers: int = 1,
    log: Callable[[str], None] = print,
) -> pd.DataFrame:
    """Add the optional feature sets the model was trained with (I-35 other TFs' motifs).

    The other TFs' motifs are scanned with every motif in the context, as in training (not only the chosen TFs).
    Ancestral (I-32) and conservation (I-31) features are not computed here: a model that needs them is refused."""
    need = set(model.features)
    unsupported = need & set(F.ANCESTRAL_FEATURES + F.CONSERVATION_FEATURES)
    if unsupported:
        raise ValueError(
            f"model needs features predict does not compute yet: {', '.join(sorted(unsupported))}"
        )
    if need & set(F.OTHER_FEATURES):
        from asebind.model import other_motifs

        oth = other_motifs.build(rows, seqs, ctx.motifs, workers=workers, log=log)
        X = pd.concat([X.drop(columns=[c for c in oth.columns if c in X]), oth.set_index(X.index)], axis=1)
    return X


def run(
    variants: Path,
    genome_fasta: Path,
    resources_root: Path,
    model_path: Path,
    out: Path,
    tfs: str | Sequence[str] = "all",
    exclude: Sequence[str] = (),
    risk_allele_column: str | None = None,
    pwm_only_tier: bool = True,
    workers: int = 1,
    log: Callable[[str], None] = print,
) -> dict[str, Path]:
    out.mkdir(parents=True, exist_ok=True)
    model = BindingModel.load(model_path)
    ctx = load_context(resources_root)
    v = read_variants(variants, risk_allele_column)
    with Fasta(genome_fasta) as g:
        checked = check_alleles(v, g)
        bc = build_check(checked)
        log(f"variants {bc['variants']}, matching the genome {bc['matching_genome']} ({bc['fraction']:.1%})")
        if not bc["build_ok"]:
            log("WARNING: fewer than 90% of variants match this genome; is the build right?")
        usable = checked[checked["allele_check"] != "ref_mismatch"].reset_index(drop=True)
        # effect allele: the risk allele when it is the reference base, else alt
        risk_ref = usable["direction"].eq("risk_is_ref").to_numpy()
        usable["base_allele"] = np.where(risk_ref, usable["alt"], usable["ref"])
        usable["effect_allele"] = np.where(risk_ref, usable["ref"], usable["alt"])
        usable["direction"] = np.where(risk_ref, "risk_vs_other", usable["direction"])
        seqs, _ = F.flanks(g, usable)

    trained = set(model.info.get("tfs", []))
    if tfs == "all" or tfs == ["all"]:
        chosen = sorted(set(ctx.motifs) & trained) if trained else sorted(ctx.motifs)
    else:
        chosen = sorted({t.upper() for t in ([tfs] if isinstance(tfs, str) else tfs)})
    chosen = [t for t in chosen if t not in {e.upper() for e in exclude}]
    tiers = {t: tier(ctx, t) for t in chosen}
    missing = [t for t, tr in tiers.items() if tr == "none"]
    if missing:
        log(f"no motif for {len(missing)} TF(s), skipped: {', '.join(missing[:20])}")
    chosen = [t for t in chosen if tiers[t] != "none" and (pwm_only_tier or tiers[t] == "pbm+pwm")]
    log(f"{len(usable)} variants x {len(chosen)} TFs")

    rows = usable.loc[usable.index.repeat(len(chosen))].reset_index(drop=True)
    rows["tf"] = np.tile(chosen, len(usable))
    rep_seqs = [s for s in seqs for _ in chosen]
    feat_rows = rows.assign(ref=rows["base_allele"], alt=rows["effect_allele"])
    X = F.build(feat_rows, rep_seqs, ctx, workers=workers, log=log)
    X = add_model_features(model, X, feat_rows, rep_seqs, ctx, workers=workers, log=log)
    p = model.predict_proba(X)
    res = rows[
        [
            "id",
            "chrom",
            "pos",
            "ref",
            "alt",
            "base_allele",
            "effect_allele",
            "direction",
            "allele_check",
            "strand_ambiguous",
            "tf",
        ]
    ].copy()
    res["tier"] = res["tf"].map(tiers)
    for c, lab in enumerate(LABELS):
        res[f"p_{lab}"] = p[:, c]
    best = p.argmax(1)
    res["call"] = np.where((best < 2) & (p.max(1) >= CALL_MIN_P), np.array(LABELS)[best], "none")
    for k in ("lp_ref", "lp_alt", "d_lp", "lp_best", "e_max_ref", "e_max_alt"):
        res[k] = X[k].to_numpy()
    res = res.rename(
        columns={
            "lp_ref": "motif_lp_base",
            "lp_alt": "motif_lp_effect",
            "e_max_ref": "escore_base",
            "e_max_alt": "escore_effect",
        }
    )
    res["_called"] = res["call"].ne("none")
    res = res.sort_values(["id", "_called", "p_none"], ascending=[True, False, True]).drop(columns="_called")

    paths = {
        "predictions": out / "asebind_predictions.tsv",
        "variants": out / "asebind_variants.tsv",
        "xlsx": out / "asebind_predictions.xlsx",
    }
    res.to_csv(paths["predictions"], sep="\t", index=False, float_format="%.4g")
    checked.to_csv(paths["variants"], sep="\t", index=False)
    calls = res[res["call"] != "none"]
    with pd.ExcelWriter(paths["xlsx"]) as xw:
        pd.DataFrame(
            [
                (
                    "What",
                    "ASEbind predictions: calibrated P(gain/loss/none) of TF binding for the effect allele.",
                ),
                (
                    "Effect allele",
                    "Risk allele if a risk column was given, else ALT; base allele is the other one.",
                ),
                ("Call", f"gained/lost when that probability is the largest and >= {CALL_MIN_P}; else none."),
                ("Tier", "pbm+pwm: PBM E-scores and PWMs; pwm: PWMs only (lower evidence)."),
                ("Model", str(model_path)),
                ("Build check", f"{bc['matching_genome']}/{bc['variants']} variants match the genome"),
            ],
            columns=["Item", "Meaning"],
        ).to_excel(xw, sheet_name="Read me", index=False)
        calls.to_excel(xw, sheet_name="Calls", index=False)
        res.to_excel(xw, sheet_name="All TFs", index=False)
        checked.to_excel(xw, sheet_name="Variants", index=False)
    return paths
