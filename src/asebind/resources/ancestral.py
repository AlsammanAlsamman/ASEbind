"""Ancestral alleles (I-32) from the Ensembl EPO primate reconstruction, one FASTA per chromosome.

Case carries confidence: upper case = high confidence, lower case = low confidence; N, -, . = unknown.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from asebind.resources.fetch import FetchError, manifest
from asebind.resources.genome import Fasta

_CHROM = re.compile(r"homo_sapiens_ancestor_([0-9XYMT]+)\.fa$")


class Ancestral:
    def __init__(self, folder: str | Path) -> None:
        self.files: dict[str, Path] = {}
        for p in Path(folder).rglob("homo_sapiens_ancestor_*.fa"):
            m = _CHROM.search(p.name)
            if m:
                self.files[m.group(1)] = p
        if not self.files:
            raise FetchError(f"no homo_sapiens_ancestor_<chrom>.fa under {folder}")
        self._open: dict[str, Fasta] = {}

    @classmethod
    def from_resources(cls, root: str | Path) -> Ancestral:
        if manifest("ancestral_grch38", Path(root)) is None:
            raise FetchError(f"ancestral_grch38: not fetched under {root} (run `asebind fetch ancestral_grch38`)")
        return cls(Path(root) / "ancestral_grch38")

    def base(self, chrom: str, pos1: int) -> str:
        """Ancestral base at a 1-based GRCh38 position, case kept; '' when the chromosome has no file."""
        c = str(chrom).removeprefix("chr")
        c = "MT" if c == "M" else c
        if c not in self.files:
            return ""
        if c not in self._open:
            self._open[c] = Fasta(self.files[c])
        fa = self._open[c]
        name = next(iter(fa.index))
        return fa.fetch(name, pos1 - 1, pos1, upper=False)

    def close(self) -> None:
        for f in self._open.values():
            f.close()
        self._open.clear()

    def __enter__(self) -> Ancestral:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def ancestral_features(anc: Ancestral, rows: pd.DataFrame) -> pd.DataFrame:
    """ANCESTRAL_FEATURES (see ``features``) for rows with chrom, pos (1-based GRCh38), ref, alt."""
    known = np.zeros(len(rows))
    direction = np.zeros(len(rows))
    for i, (c, p, r, a) in enumerate(zip(rows["chrom"], rows["pos"], rows["ref"], rows["alt"], strict=True)):
        b = anc.base(c, int(p))
        if not b or b.upper() not in "ACGT":
            continue
        w = 1.0 if b.isupper() else 0.5
        if b.upper() == str(r).upper():
            known[i], direction[i] = w, w  # ref ancestral: alt is the derived allele
        elif b.upper() == str(a).upper():
            known[i], direction[i] = w, -w
    return pd.DataFrame({"anc_known": known, "anc_dir": direction}, index=rows.index)
