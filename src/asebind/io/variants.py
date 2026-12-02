"""Read variants (VCF or TSV) and check their alleles against the reference genome (I-5, I-6).

Every variant ends up with ``ref`` = the genome's base and ``alt`` = the other allele, plus flags that say what
was done: alleles given the other way round, given on the minus strand, strand-ambiguous (A/T, C/G), or not
matching the genome at all. With a risk/effect allele, ``direction`` says whether the reported change is for the
risk allele (``risk_vs_other``) so callers can read P(gain) as "the risk allele gains binding".
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

_COMP = {"A": "T", "C": "G", "G": "C", "T": "A"}


def read_variants(path: str | Path, risk_allele_column: str | None = None) -> pd.DataFrame:
    """VCF (``#CHROM POS ID REF ALT``; multi-allelic ALT split) or TSV with columns chrom, pos, ref, alt
    (optional id and a risk-allele column). Only single-nucleotide variants are kept."""
    path = Path(path)
    text_head = path.open(encoding="utf-8", errors="replace").readline()
    if text_head.startswith("##fileformat=VCF") or path.suffix in (".vcf",) or path.name.endswith(".vcf.gz"):
        df = _read_vcf(path)
    else:
        df = pd.read_csv(path, sep="\t", dtype=str, comment=None)
        df.columns = [c.strip().lstrip("#").lower() for c in df.columns]
        need = {"chrom", "pos", "ref", "alt"}
        if not need <= set(df.columns):
            raise ValueError(f"{path}: needs columns {sorted(need)} (got {list(df.columns)})")
        if "id" not in df.columns:
            df["id"] = df["chrom"] + ":" + df["pos"] + ":" + df["ref"] + ":" + df["alt"]
        rc = risk_allele_column.lower() if risk_allele_column else None
        if rc and rc not in df.columns:
            raise ValueError(f"{path}: risk allele column {risk_allele_column!r} not found")
        df["risk_allele"] = df[rc].str.upper() if rc else pd.NA
        df = df[["id", "chrom", "pos", "ref", "alt", "risk_allele"]]
    df["pos"] = df["pos"].astype(int)
    df["ref"], df["alt"] = df["ref"].str.upper(), df["alt"].str.upper()
    snv = df["ref"].str.fullmatch("[ACGT]") & df["alt"].str.fullmatch("[ACGT]")
    return df[snv].reset_index(drop=True)


def _read_vcf(path: Path) -> pd.DataFrame:
    rows = []
    opener = __import__("gzip").open if path.name.endswith(".gz") else open
    with opener(path, "rt") as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            f = line.rstrip("\n").split("\t")
            for alt in f[4].split(","):
                vid = f[2] if f[2] not in (".", "") else f"{f[0]}:{f[1]}:{f[3]}:{alt}"
                rows.append((vid, f[0], f[1], f[3], alt))
    df = pd.DataFrame(rows, columns=["id", "chrom", "pos", "ref", "alt"])
    df["risk_allele"] = pd.NA
    return df


def check_alleles(df: pd.DataFrame, genome) -> pd.DataFrame:
    """Orient every variant to the genome's reference base and record what had to be done."""
    out = df.copy()
    gref = np.array([genome.base(c, int(p)) for c, p in zip(out["chrom"], out["pos"], strict=True)])
    ref, alt = out["ref"].to_numpy(), out["alt"].to_numpy()
    comp_ref = np.array([_COMP.get(a, "N") for a in ref])
    comp_alt = np.array([_COMP.get(a, "N") for a in alt])
    ambiguous = np.array([_COMP.get(r) == a for r, a in zip(ref, alt, strict=True)])
    status = np.full(len(out), "ok", dtype=object)
    new_ref, new_alt = ref.copy(), alt.copy()
    swapped = (ref != gref) & (alt == gref)
    status[swapped] = "alleles_swapped"
    new_ref[swapped], new_alt[swapped] = alt[swapped], ref[swapped]
    flip = (ref != gref) & (alt != gref) & ~ambiguous & (comp_ref == gref)
    status[flip] = "strand_flipped"
    new_ref[flip], new_alt[flip] = comp_ref[flip], comp_alt[flip]
    flip_swap = (ref != gref) & (alt != gref) & ~ambiguous & (comp_alt == gref)
    status[flip_swap] = "strand_flipped_and_swapped"
    new_ref[flip_swap], new_alt[flip_swap] = comp_alt[flip_swap], comp_ref[flip_swap]
    bad = new_ref != gref
    status[bad] = "ref_mismatch"
    out["given_ref"], out["given_alt"] = ref, alt
    out["ref"], out["alt"] = new_ref, new_alt
    out["genome_ref"] = gref
    out["allele_check"] = status
    out["strand_ambiguous"] = ambiguous
    risk = out["risk_allele"].astype("string")
    flipped = np.isin(status, ["strand_flipped", "strand_flipped_and_swapped"])
    risk_on_plus = np.where(flipped, risk.map(lambda a: _COMP.get(a, a) if isinstance(a, str) else a), risk)
    out["direction"] = np.where(
        risk.isna(),
        "alt_vs_ref",
        np.where(
            risk_on_plus == out["alt"],
            "risk_vs_other",
            np.where(risk_on_plus == out["ref"], "risk_is_ref", "risk_unmatched"),
        ),
    )
    return out


def build_check(checked: pd.DataFrame) -> dict:
    """Share of variants whose stated alleles include the genome base (I-6). Below 0.9 the build is likely wrong."""
    n = len(checked)
    ok = int((checked["allele_check"] != "ref_mismatch").sum())
    frac = ok / n if n else float("nan")
    return {"variants": n, "matching_genome": ok, "fraction": frac, "build_ok": bool(n == 0 or frac >= 0.9)}
