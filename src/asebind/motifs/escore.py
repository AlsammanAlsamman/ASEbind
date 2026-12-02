"""CIS-BP PBM 8-mer E-scores (I-13/I-18 PBM tier).

The CIS-BP table (one row per 8-mer, one column per PBM experiment, ~3 GB of text) is converted once to a
float16 matrix (``escores.npy``) plus ``columns.tsv`` and ``kmers.txt``, then memory-mapped.
Column names look like ``M00056_3.10:Badis08:ABF1_4505.2_ArrayA``; the TF symbol is the third field up to the
first underscore, upper-cased (mouse/human orthologue symbols then coincide, I-34).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

_COMP = str.maketrans("ACGT", "TGCA")


def revcomp(s: str) -> str:
    return s.translate(_COMP)[::-1]


def column_tf(col: str) -> str:
    """TF symbol of an experiment column; "" for PBMs of mutant proteins (Barrera 2016 arrays other than _REF_)."""
    parts = col.split(":")
    name = parts[2] if len(parts) >= 3 else col
    if len(parts) >= 2 and parts[1].startswith("Barrera") and "_REF_" not in name:
        return ""
    return name.split("_")[0].upper()


def build_cache(table: str | Path, outdir: str | Path, chunksize: int = 2000) -> Path:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    header = pd.read_csv(table, sep="\t", nrows=0).columns.tolist()
    cols = header[1:]
    kmers: list[str] = []
    blocks = []
    for chunk in pd.read_csv(table, sep="\t", chunksize=chunksize, dtype={header[0]: str}, low_memory=False):
        km = chunk.iloc[:, 0].fillna("").str.upper()
        # CIS-BP lists each 8-mer / reverse-complement pair once; rows without a valid 8-mer (the unlabelled
        # reverse-complement half of some exports) are dropped: lookups try both orientations.
        ok = km.str.fullmatch("[ACGT]{8}").to_numpy()
        kmers.extend(km[ok].tolist())
        vals = chunk.loc[ok, chunk.columns[1:]].apply(pd.to_numeric, errors="coerce")
        blocks.append(vals.to_numpy(np.float16))
    if not kmers:
        raise ValueError(f"{table}: no 8-mer rows")
    mat = np.vstack(blocks)
    (outdir / "kmers.txt").write_text("\n".join(kmers) + "\n")
    pd.DataFrame({"column": cols, "tf": [column_tf(c) for c in cols]}).to_csv(
        outdir / "columns.tsv", sep="\t", index=False
    )
    tmp = outdir / "escores.tmp.npy"
    np.save(tmp, mat)
    tmp.replace(
        outdir / "escores.npy"
    )  # written last: its presence (with kmers.txt) means the cache is complete
    return outdir


class EscoreTable:
    def __init__(self, cache_dir: str | Path) -> None:
        d = Path(cache_dir)
        self.mat = np.load(d / "escores.npy", mmap_mode="r")
        self.columns = pd.read_csv(d / "columns.tsv", sep="\t")
        kmers = (d / "kmers.txt").read_text().split()
        self.row = {}
        for i, k in enumerate(kmers):
            self.row[k] = i
            self.row.setdefault(revcomp(k), i)
        self._tf_cols = {k: v for k, v in self.columns.fillna("").groupby("tf").indices.items() if k}

    def tfs(self) -> set[str]:
        return set(self._tf_cols)

    def tf_matrix(self, tf: str) -> np.ndarray | None:
        """32896-ish x n_experiments float32 matrix for one TF, or None when the TF has no PBM data."""
        idx = self._tf_cols.get(tf.upper())
        if idx is None:
            return None
        return np.asarray(self.mat[:, idx], dtype=np.float32)

    def kmer_rows(self, seqs: list[str], centre: int, k: int = 8) -> np.ndarray:
        """n x k row indices of the k 8-mers that contain the centre base (-1 where the 8-mer has an N)."""
        out = np.full((len(seqs), k), -1, dtype=np.int64)
        for i, s in enumerate(seqs):
            for j, st in enumerate(range(centre - k + 1, centre + 1)):
                out[i, j] = self.row.get(s[st : st + k], -1)
        return out


def escore_features(
    table: EscoreTable, tf: str, ref_seqs: list[str], alt_seqs: list[str], centre: int
) -> dict:
    """Per sequence: max E-score over the 8 overlapping 8-mers (max over the TF's experiments), mean over
    experiments of that max, and the number of 8-mers above 0.35 (a common 'bound' cut-off)."""
    m = table.tf_matrix(tf)
    n = len(ref_seqs)
    if m is None:
        nan = np.full(n, np.nan)
        return {f"{f}_{a}": nan for f in ("e_max", "e_mean", "e_nbound") for a in ("ref", "alt")}
    out = {}
    for allele, seqs in (("ref", ref_seqs), ("alt", alt_seqs)):
        rows = table.kmer_rows(seqs, centre)
        vals = np.where(rows[..., None] >= 0, m[np.clip(rows, 0, None)], np.nan)  # n x 8 x experiments
        with np.errstate(all="ignore"):
            per_exp = np.nanmax(vals, axis=1)  # n x experiments
            out[f"e_max_{allele}"] = np.nanmax(per_exp, axis=1)
            out[f"e_mean_{allele}"] = np.nanmean(per_exp, axis=1)
            out[f"e_nbound_{allele}"] = np.nansum(np.nanmax(vals, axis=2) > 0.35, axis=1).astype(float)
    return out
