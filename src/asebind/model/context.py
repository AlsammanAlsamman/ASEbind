"""Load the fetched resources into a feature ``Context``: PWMs per TF and the E-score table.

PWMs: HOCOMOCO v12 for every TF it covers; JASPAR 2024 only for TFs that HOCOMOCO lacks (I-18). E-scores: the
CIS-BP 3.10 cache when it exists. A TF's evidence tier is ``pbm+pwm`` when it has both, otherwise ``pwm``.
"""

from __future__ import annotations

from pathlib import Path

from asebind.model.features import Context
from asebind.motifs.escore import EscoreTable
from asebind.motifs.pwm import Motif, by_tf, hocomoco_tfs, hocomoco_uniprot_symbols, read_meme
from asebind.resources.fetch import FetchError, resource_file

ESCORE_CACHE = "cisbp_escores_3.10/cache"


def load_motifs(root: Path) -> dict[str, list[Motif]]:
    motifs: dict[str, list[Motif]] = {}
    try:
        meme = resource_file("hocomoco_v12", root, "*.meme")
        ann = resource_file("hocomoco_v12", root, "*annotation.jsonl")
        motifs = by_tf(read_meme(meme, "hocomoco_v12", hocomoco_tfs(ann)))
    except FetchError:
        pass
    try:
        jaspar = by_tf(read_meme(resource_file("jaspar2024", root, "*meme*.txt"), "jaspar2024"))
        for tf, ms in jaspar.items():
            motifs.setdefault(tf, ms)
    except FetchError:
        pass
    if not motifs:
        raise FetchError(f"no motif collection under {root}: run `asebind fetch hocomoco_v12 jaspar2024`")
    return motifs


def uniprot_symbols(root: Path) -> dict[str, str]:
    """UniProt entry name -> gene symbol (HOCOMOCO v12 annotation); empty when HOCOMOCO is not fetched."""
    try:
        return hocomoco_uniprot_symbols(resource_file("hocomoco_v12", Path(root), "*annotation.jsonl"))
    except FetchError:
        return {}


def load_context(root: str | Path, escores: bool = True) -> Context:
    root = Path(root)
    table = None
    if escores and (root / ESCORE_CACHE / "escores.npy").exists():
        table = EscoreTable(root / ESCORE_CACHE)
    return Context(motifs=load_motifs(root), escores=table)


def tier(ctx: Context, tf: str) -> str:
    tf = tf.upper()
    if tf not in ctx.motifs:
        return "none"
    if ctx.escores is not None and tf in ctx.escores.tfs():
        return "pbm+pwm"
    return "pwm"
