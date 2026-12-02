"""Conservation (I-31): base-wise phyloP from bigWig tracks, used as a weight, never as a direction.

Tracks (GRCh38): UCSC phyloP 100-way vertebrates and the Zoonomia 241-mammal Cactus phyloP. Positive = conserved,
negative = fast-evolving. Reading bigWig needs the optional ``pyBigWig`` package (``pip install asebind[evolution]``).

Features (symmetric, a swap leaves them unchanged), each for both tracks (prefix p100_ / p241_):
- *_snp: phyloP at the SNP; *_w7 / *_w21: mean over +-3 / +-10 bases.
One antisymmetric feature ties conservation to the motif change: cons_d_lp = d_lp x max(p241_snp, 0)
(falls back to p100 when the 241-way value is missing).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from asebind.resources.fetch import FetchError, resource_file

TRACKS = {"p100": ("phylop100_hg38", "*.bw"), "p241": ("zoonomia241_phylop_hg38", "*.bw")}
WINDOWS = {"w7": 3, "w21": 10}


def open_tracks(root: str | Path) -> dict[str, object]:
    try:
        import pyBigWig
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise FetchError("conservation features need pyBigWig: pip install 'asebind[evolution]'") from e
    out = {}
    for prefix, (name, pattern) in TRACKS.items():
        try:
            out[prefix] = pyBigWig.open(str(resource_file(name, Path(root), pattern)))
        except FetchError:
            continue
    if not out:
        raise FetchError(f"no conservation track under {root}: run `asebind fetch {' '.join(n for n, _ in TRACKS.values())}`")
    return out


def _values(bw, chrom: str, start: int, end: int) -> np.ndarray:
    """phyloP over [start, end) (0-based), NaN where the track has no value or the chromosome is absent."""
    chroms = bw.chroms()
    c = chrom if chrom in chroms else ("chr" + chrom if "chr" + chrom in chroms else None)
    if c is None:
        return np.full(end - start, np.nan)
    start, end = max(start, 0), min(end, chroms[c])
    return np.asarray(bw.values(c, start, end, numpy=True), dtype=float)


def conservation_features(tracks: dict[str, object], rows: pd.DataFrame) -> pd.DataFrame:
    """CONSERVATION_FEATURES for rows with chrom, pos (1-based GRCh38) and, for cons_d_lp, d_lp."""
    n = len(rows)
    half = max(WINDOWS.values())
    # each distinct position read once, in genome order
    pos = pd.DataFrame({"c": rows["chrom"].astype(str).to_numpy(), "p": rows["pos"].astype(int).to_numpy()})
    uniq = pos.drop_duplicates().sort_values(["c", "p"]).reset_index(drop=True)
    row_u = pos.merge(uniq.reset_index(), on=["c", "p"], how="left")["index"].to_numpy()
    u: dict[str, np.ndarray] = {}
    for prefix in TRACKS:
        u[f"{prefix}_snp"] = np.full(len(uniq), np.nan)
        for w in WINDOWS:
            u[f"{prefix}_{w}"] = np.full(len(uniq), np.nan)
    for prefix, bw in tracks.items():
        for i, (c, p) in enumerate(zip(uniq["c"], uniq["p"], strict=True)):
            v = _values(bw, c, p - 1 - half, p + half)
            if len(v) != 2 * half + 1:  # chromosome end: leave NaN
                continue
            u[f"{prefix}_snp"][i] = v[half]
            for w, k in WINDOWS.items():
                seg = v[half - k : half + k + 1]
                u[f"{prefix}_{w}"][i] = np.nanmean(seg) if np.isfinite(seg).any() else np.nan
    f = {k: a[row_u] for k, a in u.items()}
    cons = np.where(np.isfinite(f["p241_snp"]), f["p241_snp"], f["p100_snp"])
    d = rows["d_lp"].to_numpy(float) if "d_lp" in rows else np.full(n, np.nan)
    f["cons_d_lp"] = d * np.clip(np.nan_to_num(cons), 0, None)
    return pd.DataFrame(f, index=rows.index)
