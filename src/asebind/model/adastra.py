"""Training labels from ADASTRA (release Mabel v6.1, hg38): every tested heterozygous SNV in a TF's ChIP-seq.

Labels for the alt allele relative to the ref allele:
- ``gained``: Alt-ASB (alt allele preferred: ``fdrp_bh_alt`` < fdr, ``fdrp_bh_ref`` >= fdr, ``es_mean_alt`` > 0);
- ``lost``: Ref-ASB (the mirror image);
- ``none``: tested, well covered (``total_cover`` >= min_cover) and clearly balanced (both FDR >= none_fdr).
  These are SNPs inside the TF's own peaks with no allelic imbalance: a real "no change" class, unlike
  SNPeBoT's "none" rows (benchmarks/REPORT.md, section 2).
ADASTRA's motif columns (computed with HOCOMOCO v12) are kept only to cross-check our own features.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

KEEP = {
    "#chr": "chrom",
    "end": "pos",
    "ID": "rsid",
    "ref": "ref",
    "alt": "alt",
    "repeat_type": "repeat_type",
    "mean_BAD": "mean_bad",
    "n_aggregated": "n_aggregated",
    "total_cover": "total_cover",
    "es_mean_ref": "es_ref",
    "es_mean_alt": "es_alt",
    "fdrp_bh_ref": "fdr_ref",
    "fdrp_bh_alt": "fdr_alt",
    "motif_fc": "adastra_motif_fc",
    "motif_log_pref": "adastra_motif_lp_ref",
    "motif_log_palt": "adastra_motif_lp_alt",
}


def tf_symbol(uniprot_entry: str) -> str:
    """``SPI1_HUMAN`` -> ``SPI1`` (UniProt entry names; HOCOMOCO v12 uses the same prefixes)."""
    return uniprot_entry.rsplit("_", 1)[0].upper()


def label_table(d: pd.DataFrame, fdr: float = 0.05, none_fdr: float = 0.5, min_cover: int = 40) -> pd.Series:
    fr, fa = d["fdr_ref"].astype(float), d["fdr_alt"].astype(float)
    er = pd.to_numeric(d["es_ref"], errors="coerce")
    ea = pd.to_numeric(d["es_alt"], errors="coerce")
    lab = pd.Series(pd.NA, index=d.index, dtype="object")
    lab[(fa < fdr) & (fr >= fdr) & (ea > 0)] = "gained"
    lab[(fr < fdr) & (fa >= fdr) & (er > 0)] = "lost"
    lab[(fr >= none_fdr) & (fa >= none_fdr) & (d["total_cover"] >= min_cover)] = "none"
    return lab


def read_tf(path: Path, symbol_of: dict[str, str] | None = None, **kw) -> pd.DataFrame:
    d = pd.read_csv(path, sep="\t", usecols=list(KEEP), dtype={"#chr": str, "ID": str}, low_memory=False)
    d = d.rename(columns=KEEP)
    d = d[d["ref"].str.len().eq(1) & d["alt"].str.len().eq(1)]
    d["label"] = label_table(d, **kw)
    d = d[d["label"].notna()].copy()
    d["uniprot"] = path.stem
    d["tf"] = (symbol_of or {}).get(path.stem.upper(), tf_symbol(path.stem))
    return d


def build_labels(
    tf_dir: str | Path,
    tfs_with_motifs: set[str] | None = None,
    min_asb: int = 20,
    none_per_asb: float = 2.0,
    min_none: int = 200,
    seed: int = 0,
    log: Callable[[str], None] = print,
    symbol_of: dict[str, str] | None = None,
    **kw,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """All TFs: labelled rows (``none`` subsampled to at most ``none_per_asb`` x the ASB count, at least
    ``min_none``) and a per-TF count table. TFs without a motif in our collections or with < ``min_asb`` ASBs are
    counted but left out."""
    rng = np.random.default_rng(seed)
    parts, counts = [], []
    files = sorted(Path(tf_dir).glob("*_HUMAN.tsv"))
    for i, f in enumerate(files, 1):
        d = read_tf(f, symbol_of, **kw)
        n = d["label"].value_counts()
        n_asb = int(n.get("gained", 0) + n.get("lost", 0))
        tf = (symbol_of or {}).get(f.stem.upper(), tf_symbol(f.stem))
        has_motif = tfs_with_motifs is None or tf in tfs_with_motifs
        keep = has_motif and n_asb >= min_asb
        row = {
            "tf": tf,
            "uniprot": f.stem,
            "gained": int(n.get("gained", 0)),
            "lost": int(n.get("lost", 0)),
            "none_available": int(n.get("none", 0)),
            "has_motif": has_motif,
            "used": keep,
        }
        if keep:
            none = d[d["label"] == "none"]
            cap = max(min_none, int(none_per_asb * n_asb))
            if len(none) > cap:
                none = none.iloc[np.sort(rng.choice(len(none), cap, replace=False))]
            d = pd.concat([d[d["label"] != "none"], none])
            row["none_used"] = int((d["label"] == "none").sum())
            parts.append(d)
        counts.append(row)
        if i % 100 == 0:
            log(f"labels: {i}/{len(files)} TF files")
    out = pd.concat(parts, ignore_index=True)
    out["snp"] = out["chrom"] + ":" + out["pos"].astype(str) + ":" + out["ref"] + ":" + out["alt"]
    return out, pd.DataFrame(counts)
