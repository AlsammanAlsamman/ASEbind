"""Feature sets compared in the re-test (I-11, I-13).

Every set is built so that swapping the alleles maps it in a known way; the antisymmetry diagnostic
(models.flip_rate) then shows whether a model respects it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from asebind.benchmark.asbdata import NW_ALT, NW_REF, W_ALT, W_REF

P_FLOOR = 1e-300


def _log10p(p: pd.Series) -> np.ndarray:
    return np.log10(np.clip(p.to_numpy(dtype=float), P_FLOOR, 1.0))


def delta_motif(df: pd.DataFrame) -> np.ndarray:
    """Motif-match change alone: d = -log10 p(alt) - (-log10 p(ref)), and |d|. Positive d = better match on alt."""
    d = _log10p(df["p_ref"]) - _log10p(df["p_alt"])
    return np.column_stack([d, np.abs(d)])


def delta_escore(df: pd.DataFrame) -> np.ndarray:
    """PBM E-score change alone: max and mean of the windowed scores (alt - ref), and their absolute values."""
    wr, wa = df[W_REF].to_numpy(float), df[W_ALT].to_numpy(float)
    dmax = wa.max(1) - wr.max(1)
    dmean = wa.mean(1) - wr.mean(1)
    return np.column_stack([dmax, dmean, np.abs(dmax), np.abs(dmean)])


def engineered(df: pd.DataFrame) -> np.ndarray:
    """Explicit differences plus allele-symmetric context (I-13): what a small model should need."""
    wr, wa = df[W_REF].to_numpy(float), df[W_ALT].to_numpy(float)
    nr, na = df[NW_REF].to_numpy(float), df[NW_ALT].to_numpy(float)
    lr, la = _log10p(df["p_ref"]), _log10p(df["p_alt"])
    diff = np.column_stack([wa - wr, na - nr, (lr - la)[:, None]])
    summ = np.column_stack([wa + wr, na + nr, (lr + la)[:, None]])
    extra = np.column_stack(
        [
            wa.max(1) - wr.max(1),
            np.abs(wa.max(1) - wr.max(1)),
            np.abs(lr - la),
            df["motif_change"].to_numpy(float),
        ]
    )
    return np.column_stack([diff, summ, extra])


def cnn_grid(df: pd.DataFrame) -> np.ndarray:
    """SNPeBoT's CNN input: 30 windowed E-scores then the two raw best-hit p-values, row-major into 8 x 4."""
    x = np.column_stack(
        [
            df[W_REF].to_numpy(float),
            df[W_ALT].to_numpy(float),
            df["p_ref"].to_numpy(float),
            df["p_alt"].to_numpy(float),
        ]
    )
    return x.reshape(-1, 8, 4, 1)


FEATURE_SETS = {
    "delta_motif": delta_motif,
    "delta_escore": delta_escore,
    "engineered": engineered,
    "cnn_grid": cnn_grid,
}
