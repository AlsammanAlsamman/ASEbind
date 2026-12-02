"""Features for one (variant, TF) pair, built from the genome, the TF's PWMs and (when present) its PBM E-scores.

Every feature is one of three kinds, so swapping the two alleles is an exact operation (I-12, I-13):
- symmetric (unchanged by a swap): best site strength over both alleles, information content at the SNP, GC;
- paired ``*_ref`` / ``*_alt`` (exchanged by a swap);
- antisymmetric (negated by a swap): explicit alt-minus-ref differences.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd

from asebind.motifs.escore import EscoreTable, escore_features
from asebind.motifs.pwm import Motif, one_hot, scan_snp

FLANK = 30  # bases each side of the SNP; longer than any HOCOMOCO/JASPAR motif overlap needs
SITE_LP = 3.0  # -log10 p for "a site is present"

PAIRED = ["lp", "lp_mean", "e_max", "e_mean", "e_nbound"]
ANTI = ["d_lp", "d_site_bits", "d_lp_mean", "d_lp_maxabs", "d_e_max", "d_e_mean"]
SYM = ["lp_best", "lp_worse", "ic_snp", "snp_rel_pos", "n_motifs", "n_motifs_site", "has_pbm", "gc"]
FEATURES = SYM + [f"{p}_{a}" for p in PAIRED for a in ("ref", "alt")] + ANTI

# I-35: the other TFs' motifs at the SNP (built by ``other_motifs``; optional columns)
OTH_SYM = ["oth_lp_best"]
OTH_PAIRED = ["oth_nsite", "oth_up"]
OTH_ANTI = ["oth_d_sum"]
OTHER_FEATURES = OTH_SYM + [f"{p}_{a}" for p in OTH_PAIRED for a in ("ref", "alt")] + OTH_ANTI

# I-32: ancestral vs derived allele (built by ``resources.ancestral``; optional columns)
ANC_SYM = [
    "anc_known"
]  # 1: high-confidence ancestral base equals ref or alt; 0.5: low confidence; 0: unknown
ANC_ANTI = [
    "anc_dir"
]  # +anc_known when the alt allele is derived (ref ancestral), -anc_known when alt is ancestral
ANCESTRAL_FEATURES = ANC_SYM + ANC_ANTI

# I-31: conservation as a weight (built by ``resources.conservation``; optional columns)
CONS_SYM = [f"{t}_{w}" for t in ("p100", "p241") for w in ("snp", "w7", "w21")]
CONS_ANTI = ["cons_d_lp"]  # d_lp x max(phyloP at the SNP, 0)
CONSERVATION_FEATURES = CONS_SYM + CONS_ANTI


def swap(X: pd.DataFrame) -> pd.DataFrame:
    """The same rows with the two alleles exchanged (exact for every feature in FEATURES and OTHER_FEATURES)."""
    out = X.copy()
    for p in PAIRED + OTH_PAIRED:
        if f"{p}_ref" in X:
            out[f"{p}_ref"], out[f"{p}_alt"] = X[f"{p}_alt"].to_numpy(), X[f"{p}_ref"].to_numpy()
    for a in ANTI + OTH_ANTI + ANC_ANTI + CONS_ANTI:
        if a in X:
            out[a] = -X[a]
    return out


@dataclass
class Context:
    """What a worker needs: sequences come from the caller; motifs and E-scores per TF."""

    motifs: dict[str, list[Motif]]
    escores: EscoreTable | None = None


def flanks(genome, rows: pd.DataFrame, flank: int = FLANK) -> tuple[list[str], np.ndarray]:
    """Reference sequence of +-flank around each 1-based ``pos`` (N-padded at chromosome ends), and whether the
    stated ``ref`` allele matches the genome."""
    seqs, match = [], []
    for chrom, pos, ref in zip(rows["chrom"], rows["pos"], rows["ref"], strict=True):
        start = int(pos) - 1 - flank
        s = genome.fetch(chrom, start, int(pos) + flank)
        if start < 0:
            s = "N" * (-start) + s
        s = s + "N" * (2 * flank + 1 - len(s))
        seqs.append(s)
        match.append(s[flank] == str(ref).upper())
    return seqs, np.array(match)


def with_allele(seqs: Iterable[str], alleles: Iterable[str], centre: int = FLANK) -> list[str]:
    return [s[:centre] + a.upper() + s[centre + 1 :] for s, a in zip(seqs, alleles, strict=True)]


def tf_features(
    tf: str, ref_seqs: list[str], alt_seqs: list[str], ctx: Context, centre: int = FLANK
) -> pd.DataFrame:
    n = len(ref_seqs)
    motifs = ctx.motifs.get(tf.upper(), [])
    oh_r, oh_a = one_hot(ref_seqs), one_hot(alt_seqs)
    per = []  # per motif: lp_ref, lp_alt, site delta (bits), ic at snp, relative snp position
    for m in motifs:
        r, a = scan_snp(m, oh_r, centre), scan_snp(m, oh_a, centre)
        lp_r = -np.log10(m.pvalue(r["score"]))
        lp_a = -np.log10(m.pvalue(a["score"]))
        both = np.maximum(r["window_scores"], a["window_scores"])
        b = both.argmax(1)
        idx = np.arange(n)
        d_site = a["window_scores"][idx, b] - r["window_scores"][idx, b]
        snp_i = r["window_snp_index"][b]  # SNP position in the joint best window: unchanged by a swap
        per.append((lp_r, lp_a, d_site, m.info[snp_i], snp_i / max(m.length - 1, 1)))
    f: dict[str, np.ndarray] = {}
    if per:
        lp_r = np.stack([p[0] for p in per], 1)
        lp_a = np.stack([p[1] for p in per], 1)
        d_site = np.stack([p[2] for p in per], 1)
        ic = np.stack([p[3] for p in per], 1)
        rel = np.stack([p[4] for p in per], 1)
        best = np.maximum(lp_r, lp_a).argmax(1)
        idx = np.arange(n)
        f["lp_ref"], f["lp_alt"] = lp_r[idx, best], lp_a[idx, best]
        f["lp_mean_ref"], f["lp_mean_alt"] = lp_r.mean(1), lp_a.mean(1)
        f["d_site_bits"] = d_site[idx, best]
        f["ic_snp"] = ic[idx, best]
        # position of the SNP inside the best motif, folded so that a swap or a strand flip leaves it unchanged
        f["snp_rel_pos"] = np.minimum(rel[idx, best], 1 - rel[idx, best])
        d = lp_a - lp_r
        f["d_lp_mean"] = d.mean(1)
        f["d_lp_maxabs"] = d[idx, np.abs(d).argmax(1)]
        f["n_motifs_site"] = (np.maximum(lp_r, lp_a) >= SITE_LP).sum(1).astype(float)
    else:
        nan = np.full(n, np.nan)
        for k in (
            "lp_ref",
            "lp_alt",
            "lp_mean_ref",
            "lp_mean_alt",
            "d_site_bits",
            "ic_snp",
            "snp_rel_pos",
            "d_lp_mean",
            "d_lp_maxabs",
            "n_motifs_site",
        ):
            f[k] = nan
    f["n_motifs"] = np.full(n, float(len(motifs)))
    f["lp_best"] = np.maximum(f["lp_ref"], f["lp_alt"])
    f["lp_worse"] = np.minimum(f["lp_ref"], f["lp_alt"])
    f["d_lp"] = f["lp_alt"] - f["lp_ref"]
    if ctx.escores is not None:
        f.update(escore_features(ctx.escores, tf, ref_seqs, alt_seqs, centre))
    else:
        for k in ("e_max", "e_mean", "e_nbound"):
            f[f"{k}_ref"] = f[f"{k}_alt"] = np.full(n, np.nan)
    f["has_pbm"] = (~np.isnan(f["e_max_ref"])).astype(float)
    f["d_e_max"] = f["e_max_alt"] - f["e_max_ref"]
    f["d_e_mean"] = f["e_mean_alt"] - f["e_mean_ref"]
    flank_only = [s[:centre] + s[centre + 1 :] for s in ref_seqs]  # without the SNP: symmetric under a swap
    f["gc"] = np.array([sum(c in "GC" for c in s) / max(sum(c in "ACGT" for c in s), 1) for s in flank_only])
    return pd.DataFrame({k: f[k] for k in FEATURES})


_CTX: Context | None = None


def _init(ctx: Context) -> None:
    global _CTX
    _CTX = ctx


def _work(args: tuple[str, list[str], list[str], np.ndarray]) -> tuple[np.ndarray, pd.DataFrame]:
    tf, ref_s, alt_s, idx = args
    assert _CTX is not None
    return idx, tf_features(tf, ref_s, alt_s, _CTX)


def build(
    rows: pd.DataFrame,
    seqs: list[str],
    ctx: Context,
    workers: int = 1,
    chunk: int = 20000,
    log: Callable[[str], None] = lambda s: None,
) -> pd.DataFrame:
    """Features for every row (columns chrom, pos, ref, alt, tf); ``seqs`` are the reference flanks."""
    ref_s = with_allele(seqs, rows["ref"])
    alt_s = with_allele(seqs, rows["alt"])
    jobs = []
    tfs = rows["tf"].str.upper().to_numpy()
    for tf in pd.unique(tfs):
        idx = np.flatnonzero(tfs == tf)
        for i in range(0, len(idx), chunk):
            part = idx[i : i + chunk]
            jobs.append((tf, [ref_s[j] for j in part], [alt_s[j] for j in part], part))
    out = pd.DataFrame(index=np.arange(len(rows)), columns=FEATURES, dtype=float)
    if workers > 1:
        with ProcessPoolExecutor(workers, initializer=_init, initargs=(ctx,)) as ex:
            for n_done, (idx, f) in enumerate(ex.map(_work, jobs), 1):
                out.iloc[idx] = f.to_numpy()
                if n_done % 25 == 0:
                    log(f"features: {n_done}/{len(jobs)} TF chunks")
    else:
        _init(ctx)
        for idx, f in map(_work, jobs):
            out.iloc[idx] = f.to_numpy()
    out.index = rows.index
    return out
