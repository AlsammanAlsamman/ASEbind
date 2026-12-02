"""Position weight matrices: MEME-format reader, log-odds scoring, exact p-values, scanning around a SNP (I-14).

Scores use a uniform background; p-values come from the exact score distribution of the discretised matrix
(as in FIMO / PERFECTOS-APE), so they do not depend on any external tool. Every hit that overlaps the SNP is
scanned, on both strands.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np

BASES = "ACGT"
_IDX = {b: i for i, b in enumerate(BASES)}
SCALE = 100  # score units per bit when discretising for p-values
PSEUDO = 0.01


@dataclass
class Motif:
    name: str
    tf: str  # upper-case gene symbol of the TF the motif belongs to
    source: str
    probs: np.ndarray  # L x 4 letter probabilities (A, C, G, T)
    alt_name: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def length(self) -> int:
        return self.probs.shape[0]

    @cached_property
    def logodds(self) -> np.ndarray:
        p = (self.probs + PSEUDO) / (self.probs + PSEUDO).sum(1, keepdims=True)
        return np.log2(p / 0.25)

    @cached_property
    def info(self) -> np.ndarray:
        """Information content (bits) of each column."""
        p = np.clip(self.probs, 1e-9, 1)
        return 2 + (p * np.log2(p)).sum(1)

    @cached_property
    def _int_scores(self) -> np.ndarray:
        return np.round(self.logodds * SCALE).astype(np.int64)

    @cached_property
    def _pvalue_table(self) -> tuple[int, np.ndarray]:
        """Exact P(score >= s) under the uniform background for every integer score s, as (min score, sf array)."""
        m = self._int_scores
        cur_lo = 0
        cur = np.array([1.0])
        for row in m:
            rlo = int(row.min())
            width = len(cur) + int(row.max()) - rlo
            nxt = np.zeros(width)
            for v in row:
                off = int(v) - rlo
                nxt[off : off + len(cur)] += cur * 0.25
            cur, cur_lo = nxt, cur_lo + rlo
        sf = np.cumsum(cur[::-1])[::-1]
        return cur_lo, np.clip(sf, 1e-300, 1.0)

    def pvalue(self, score_bits: np.ndarray) -> np.ndarray:
        """P(score >= s) for scores in bits (array)."""
        lo, sf = self._pvalue_table
        idx = np.round(np.asarray(score_bits) * SCALE).astype(np.int64) - lo
        idx = np.clip(idx, 0, len(sf) - 1)
        return sf[idx]

    @cached_property
    def scan_matrix(self) -> np.ndarray:
        """Log-odds rounded to 1/SCALE bit: scan scores then fall exactly on the p-value table's grid."""
        return self._int_scores / SCALE

    def reverse_complement(self) -> np.ndarray:
        return self.scan_matrix[::-1, ::-1]


def one_hot(seqs: list[str] | np.ndarray) -> np.ndarray:
    """n x len x 4 one-hot; N (or any other letter) is all zero, so it adds the column minimum below."""
    arr = np.frombuffer("".join(seqs).encode(), dtype=np.uint8).reshape(len(seqs), -1)
    out = np.zeros((*arr.shape, 4), dtype=np.float32)
    for i, b in enumerate(BASES.encode()):
        out[..., i] = arr == b
    return out


def scan_snp(motif: Motif, oh: np.ndarray, centre: int) -> dict[str, np.ndarray]:
    """Best hit overlapping position ``centre`` on either strand, for every sequence (n x len x 4 one-hot).

    Returns per sequence: best score (bits), its start offset relative to the SNP (SNP index within the motif,
    in motif orientation), strand (+1 / -1), and the score of every overlapping window (n x 2L) in a fixed order
    so two alleles can be compared at the same site.
    """
    L = motif.length
    n, length, _ = oh.shape
    starts = np.arange(centre - L + 1, centre + 1)
    ok = (starts >= 0) & (starts + L <= length)
    starts = starts[ok]
    unknown = 1.0 - oh.sum(2)  # 1 where the base is N
    out = []
    for mat in (motif.scan_matrix, motif.reverse_complement()):
        floor = mat.min(1)
        s = np.stack(
            [np.einsum("nlb,lb->n", oh[:, k : k + L], mat) + unknown[:, k : k + L] @ floor for k in starts],
            axis=1,
        )
        out.append(s)
    scores = np.concatenate(out, axis=1)  # n x (2 * windows): forward windows then reverse windows
    w = len(starts)
    pos_fwd = centre - starts  # SNP index within each window, forward orientation
    window_snp_index = np.concatenate([pos_fwd, L - 1 - pos_fwd])  # in motif orientation, per window
    window_strand = np.concatenate([np.ones(w, int), -np.ones(w, int)])
    best = scores.argmax(1)
    return {
        "score": scores[np.arange(n), best],
        "snp_index": window_snp_index[best],
        "strand": window_strand[best],
        "window_scores": scores,
        "window_snp_index": window_snp_index,
    }


def read_meme(path: str | Path, source: str, tf_of: dict[str, str] | None = None) -> list[Motif]:
    """Read a MEME-format motif file. TF symbol: ``tf_of[name]`` if given, else the name's prefix."""
    motifs: list[Motif] = []
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("MOTIF"):
            parts = line.split()
            name = parts[1]
            alt = parts[2] if len(parts) > 2 else ""
            i += 1
            while i < len(lines) and not lines[i].strip().lower().startswith("letter-probability"):
                i += 1
            i += 1
            rows = []
            while i < len(lines):
                t = lines[i].strip()
                if not t or t.startswith(("MOTIF", "URL")):
                    break
                vals = t.split()
                if len(vals) != 4:
                    break
                rows.append([float(v) for v in vals])
                i += 1
            probs = np.array(rows, dtype=float)
            probs = probs / probs.sum(1, keepdims=True)
            tf = tf_of[name] if tf_of is not None and name in tf_of else _default_tf(name, alt, source)
            motifs.append(Motif(name=name, tf=tf.upper(), source=source, probs=probs, alt_name=alt))
            continue
        i += 1
    return motifs


def _default_tf(name: str, alt: str, source: str) -> str:
    if source.startswith("hocomoco"):
        return name.split(".")[0]  # SPI1.H12CORE.0.P.B
    # JASPAR: "MA0080.6 SPI1"; dimers like "FOS::JUN" keep the first partner as TF symbol
    return (alt or name).split("::")[0]


def hocomoco_tfs(annotation_jsonl: str | Path) -> dict[str, str]:
    """Motif name -> TF gene symbol from the HOCOMOCO v12 annotation (falls back to the name prefix)."""
    import json

    out = {}
    for line in Path(annotation_jsonl).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        name = d.get("name")
        sym = (d.get("masterlist_info", {}) or {}).get("species", {}).get("HUMAN", {}).get("gene_symbol")
        if name:
            out[name] = (sym or name.split(".")[0]).upper()
    return out


def hocomoco_uniprot_symbols(annotation_jsonl: str | Path) -> dict[str, str]:
    """UniProt entry name (``ZN143_HUMAN``) -> gene symbol (``ZNF143``) from the HOCOMOCO v12 annotation."""
    import json

    out = {}
    for line in Path(annotation_jsonl).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        human = ((json.loads(line).get("masterlist_info") or {}).get("species") or {}).get("HUMAN") or {}
        if human.get("uniprot_id") and human.get("gene_symbol"):
            out[human["uniprot_id"].upper()] = human["gene_symbol"].upper()
    return out


def by_tf(motifs: list[Motif]) -> dict[str, list[Motif]]:
    out: dict[str, list[Motif]] = {}
    for m in motifs:
        out.setdefault(m.tf, []).append(m)
    return out
