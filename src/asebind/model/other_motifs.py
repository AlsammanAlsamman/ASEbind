"""I-35: the other TFs' motifs at the SNP.

Most allele-specific binding in ADASTRA sits where the TF's own motif is weak (PHASE3_REPORT.md section 2), which
points to indirect binding through partner TFs. This module scans every SNP with every TF in the motif collection
and summarises, for each (SNP, TF) row, how the *other* TFs' sites change (the row's own TF is left out).

Per TF the motif with the strongest hit over both alleles is used (as in ``features.tf_features``). Features keep
the swap rules of ``features``:
- symmetric:  oth_lp_best (best other site over both alleles);
- paired:     oth_nsite_ref/alt (other TFs with a site, -log10 p >= SITE_LP, in that allele),
              oth_up_ref/alt (largest -log10 p increase of an other TF's site towards that allele);
- antisymmetric: oth_d_sum (sum of alt-minus-ref -log10 p over other TFs with a site).

Scanning is one matrix product per motif length: every window overlapping the SNP, both strands, all motifs of
that length at once. Scores equal ``pwm.scan_snp`` (same rounded matrices, N scored as the column minimum).
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from asebind.model.features import FLANK, OTHER_FEATURES, SITE_LP, with_allele
from asebind.motifs.pwm import Motif, one_hot


class Scanner:
    """All motifs grouped by length, as matrices ready for one product per length."""

    def __init__(self, motifs: dict[str, list[Motif]]) -> None:
        self.tfs = sorted(motifs)
        col = {tf: i for i, tf in enumerate(self.tfs)}
        groups: dict[int, list[Motif]] = {}
        for tf in self.tfs:
            for m in motifs[tf]:
                groups.setdefault(m.length, []).append(m)
        self.groups = []
        for L, ms in sorted(groups.items()):
            fwd = np.stack([m.scan_matrix for m in ms])  # k x L x 4
            rev = np.stack([m.reverse_complement() for m in ms])
            W = np.concatenate([fwd, rev]).reshape(2 * len(ms), L * 4).T  # (L*4) x 2k
            floor = np.concatenate([fwd.min(2), rev.min(2)]).T  # L x 2k
            self.groups.append((L, ms, W, floor, np.array([col[m.tf] for m in ms])))

    def best_lp(self, seqs: list[str], centre: int = FLANK) -> np.ndarray:
        """n x n_TFs: -log10 p of each TF's best motif hit overlapping ``centre`` (max over its motifs)."""
        oh = one_hot(seqs)
        n, length, _ = oh.shape
        unknown = 1.0 - oh.sum(2)
        out = np.zeros((n, len(self.tfs)))
        for L, ms, W, floor, cols in self.groups:
            lo, hi = max(centre - L + 1, 0), min(centre, length - L)
            if hi < lo:
                continue
            # windows starting at lo..hi: n x w x L x 4 -> (n*w) x (L*4)
            win = sliding_window_view(oh, (L, 4), axis=(1, 2))[:, lo : hi + 1, 0]
            w = win.shape[1]
            s = win.reshape(n * w, L * 4) @ W
            unk = sliding_window_view(unknown, L, axis=1)[:, lo : hi + 1]
            if unk.any():
                s = s + unk.reshape(n * w, L) @ floor
            s = s.reshape(n, w, -1).max(1)  # best window per motif and strand
            k = len(ms)
            best = np.maximum(s[:, :k], s[:, k:])
            for j, m in enumerate(ms):
                lp = -np.log10(m.pvalue(best[:, j]))
                np.maximum(out[:, cols[j]], lp, out=out[:, cols[j]])
        return out


_SC: Scanner | None = None


def _init(sc: Scanner) -> None:
    global _SC
    _SC = sc


def _scan(args: tuple[list[str], list[str]]) -> tuple[np.ndarray, np.ndarray]:
    assert _SC is not None
    r, a = args
    return _SC.best_lp(r).astype(np.float32), _SC.best_lp(a).astype(np.float32)


def scan_snps(
    ref_seqs: list[str],
    alt_seqs: list[str],
    motifs: dict[str, list[Motif]],
    workers: int = 1,
    chunk: int = 5000,
    log: Callable[[str], None] = lambda s: None,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """TF names and two n x n_TFs float32 matrices (-log10 p, ref and alt allele)."""
    sc = Scanner(motifs)
    jobs = [(ref_seqs[i : i + chunk], alt_seqs[i : i + chunk]) for i in range(0, len(ref_seqs), chunk)]
    parts: list[tuple[np.ndarray, np.ndarray]] = []
    if workers > 1:
        with ProcessPoolExecutor(workers, initializer=_init, initargs=(sc,)) as ex:
            for i, p in enumerate(ex.map(_scan, jobs), 1):
                parts.append(p)
                if i % 10 == 0:
                    log(f"other motifs: {i}/{len(jobs)} SNP chunks")
    else:
        _init(sc)
        parts = [_scan(j) for j in jobs]
    if not parts:
        z = np.zeros((0, len(sc.tfs)), np.float32)
        return sc.tfs, z, z
    return sc.tfs, np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def row_features(
    tfs: list[str],
    LR: np.ndarray,
    LA: np.ndarray,
    snp_index: np.ndarray,
    row_tf: np.ndarray,
    chunk: int = 50000,
) -> pd.DataFrame:
    """OTHER_FEATURES for rows pointing at SNP ``snp_index`` (rows of LR/LA), leaving out each row's own TF."""
    col = {tf: i for i, tf in enumerate(tfs)}
    own = np.array([col.get(str(t).upper(), -1) for t in row_tf])
    n = len(snp_index)
    f = {k: np.zeros(n) for k in OTHER_FEATURES}
    for s in range(0, n, chunk):
        sl = slice(s, s + chunk)
        r = LR[snp_index[sl]].astype(float)
        a = LA[snp_index[sl]].astype(float)
        keep = np.ones_like(r, bool)
        o = own[sl]
        has = o >= 0
        keep[np.flatnonzero(has), o[has]] = False
        site = keep & (np.maximum(r, a) >= SITE_LP)
        d = a - r
        f["oth_lp_best"][sl] = np.where(keep, np.maximum(r, a), 0).max(1)
        f["oth_nsite_ref"][sl] = (keep & (r >= SITE_LP)).sum(1)
        f["oth_nsite_alt"][sl] = (keep & (a >= SITE_LP)).sum(1)
        f["oth_up_alt"][sl] = np.where(site, np.clip(d, 0, None), 0).max(1)
        f["oth_up_ref"][sl] = np.where(site, np.clip(-d, 0, None), 0).max(1)
        f["oth_d_sum"][sl] = np.where(site, d, 0).sum(1)
    return pd.DataFrame(f)


def build(
    rows: pd.DataFrame,
    seqs: list[str],
    motifs: dict[str, list[Motif]],
    workers: int = 1,
    log: Callable[[str], None] = lambda s: None,
) -> pd.DataFrame:
    """OTHER_FEATURES for every row (columns chrom, pos, ref, alt, tf); ``seqs`` are the reference flanks.

    Each distinct (chrom, pos, ref, alt) is scanned once."""
    key = rows["chrom"].astype(str) + ":" + rows["pos"].astype(str) + ":" + rows["ref"] + ":" + rows["alt"]
    codes, uniq = pd.factorize(key)
    first = pd.Series(np.arange(len(rows))).groupby(codes).first().to_numpy()
    u_seqs = [seqs[i] for i in first]
    ref_s = with_allele(u_seqs, rows["ref"].to_numpy()[first])
    alt_s = with_allele(u_seqs, rows["alt"].to_numpy()[first])
    log(f"other motifs: {len(uniq)} distinct SNPs x {len(motifs)} TFs")
    tfs, LR, LA = scan_snps(ref_s, alt_s, motifs, workers=workers, log=log)
    out = row_features(tfs, LR, LA, codes, rows["tf"].to_numpy())
    out.index = rows.index
    return out
