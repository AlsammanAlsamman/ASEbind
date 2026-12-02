"""Read the SNPeBoT processed ASB table and its sequence file into named columns.

Layout of ``Processed_ASB_data.csv`` (no header; Data_and_Training/README.txt, checked on the file 2026-11-30):
columns 1-15 windowed E-scores of the reference allele, 16-30 of the alternate allele; 31 motif-change indicator;
32-39 / 40-47 non-windowed E-scores ref / alt (the eight 8-mers over the SNP); 48 label (gained / lost / none);
49-50 best FIMO p-value ref / alt; 51 ID ``chrom-pos-ref-alt-TF``.

The file is the authors' data: read it for analysis, never copy it into this repository.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

W_REF = [f"w_ref_{i}" for i in range(1, 16)]
W_ALT = [f"w_alt_{i}" for i in range(1, 16)]
NW_REF = [f"nw_ref_{i}" for i in range(1, 9)]
NW_ALT = [f"nw_alt_{i}" for i in range(1, 9)]
COLUMNS = [*W_REF, *W_ALT, "motif_change", *NW_REF, *NW_ALT, "label", "p_ref", "p_alt", "id"]
LABELS = ("gained", "lost", "none")
SWAP_LABEL = {"gained": "lost", "lost": "gained", "none": "none"}

SEQ_COLUMNS = [
    "chrom",
    "pos",
    "ref",
    "alt",
    "cell_line",
    "tf_raw",
    "p_ref_asb",
    "p_alt_asb",
    "flag",
    "ratio",
    "region",
    "seq_ref",
    "seq_alt",
]


def normalise_tf(name: str) -> str:
    """One spelling per TF (``cebpb`` and ``CEBPB`` are the same factor, I-1/I-9)."""
    return name.strip().upper()


def read_processed(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, header=None, names=COLUMNS, skipinitialspace=True, dtype={"label": str, "id": str})
    if df.shape[1] != len(COLUMNS):
        raise ValueError(f"{path}: expected {len(COLUMNS)} columns, got {df.shape[1]}")
    df["label"] = df["label"].str.strip().str.lower()
    bad = sorted(set(df["label"]) - set(LABELS))
    if bad:
        raise ValueError(f"{path}: unexpected labels {bad}")
    parts = df["id"].str.strip().str.split("-", n=4, expand=True)
    if parts.shape[1] != 5 or parts.isna().any().any():
        raise ValueError(f"{path}: IDs must look like chrom-pos-ref-alt-TF")
    df["id"] = df["id"].str.strip()
    df["chrom"] = parts[0]
    df["pos"] = parts[1].astype(int)
    df["ref"] = parts[2].str.upper()
    df["alt"] = parts[3].str.upper()
    df["tf_raw"] = parts[4]
    df["tf"] = df["tf_raw"].map(normalise_tf)
    df["snp"] = df["chrom"] + ":" + df["pos"].astype(str) + ":" + df["ref"] + ":" + df["alt"]
    return df


def read_sequences(path: str | Path) -> pd.DataFrame:
    seq = pd.read_csv(path, sep="\t", header=None, names=SEQ_COLUMNS, dtype=str)
    seq["pos"] = seq["pos"].astype(int)
    seq["tf"] = seq["tf_raw"].map(normalise_tf)
    seq["cell_line"] = seq["cell_line"].str.strip().str.lower()
    return seq


def attach_cell_lines(df: pd.DataFrame, seq: pd.DataFrame) -> pd.DataFrame:
    """Add ``cell_line``: the single named cell line of the row's (SNP, TF), else ``unknown`` / ``multiple``.

    ``placeholder`` in the sequence file means no cell line was recorded.
    """
    key = ["chrom", "pos", "ref", "alt", "tf"]
    named = seq[seq["cell_line"] != "placeholder"].drop_duplicates([*key, "cell_line"])
    per = (
        named.groupby(key)["cell_line"].agg(lambda s: s.iloc[0] if len(s) == 1 else "multiple").reset_index()
    )
    out = df.drop(columns=["cell_line"], errors="ignore").merge(per, on=key, how="left")
    out["cell_line"] = out["cell_line"].fillna("unknown")
    return out


def swap_alleles(df: pd.DataFrame) -> pd.DataFrame:
    """The same rows with reference and alternate exchanged (features, p-values and label)."""
    out = df.copy()
    for a, b in ((W_REF, W_ALT), (NW_REF, NW_ALT), (["p_ref"], ["p_alt"])):
        out[a] = df[b].to_numpy()
        out[b] = df[a].to_numpy()
    out["label"] = df["label"].map(SWAP_LABEL)
    if "ref" in df and "alt" in df:
        out["ref"], out["alt"] = df["alt"].to_numpy(), df["ref"].to_numpy()
    return out


def feature_matrix(df: pd.DataFrame) -> np.ndarray:
    """All 47 numeric features in file order (used to find identical rows)."""
    return df[[*W_REF, *W_ALT, "motif_change", *NW_REF, *NW_ALT]].to_numpy(dtype=float)
