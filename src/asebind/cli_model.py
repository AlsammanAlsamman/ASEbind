"""CLI commands for resources, model building and prediction (``fetch``, ``model ...``, ``predict``).

Kept apart from cli.py so `asebind --help` stays fast: heavy imports happen inside each command.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import click

from asebind.cli import State, _csv, cli, pass_state
from asebind.config import ResolvedConfig
from asebind.runrecord import build_record, write_record


def _default_model(root: Path, name: str) -> Path:
    """<root>/models/<name>/model.joblib when trained locally, else the released model (`asebind fetch
    asebind_model`); the first path when neither exists, for the error message."""
    own = root / "models" / name / "model.joblib"
    released = root / "asebind_model" / "model.joblib"
    return own if own.exists() or not released.exists() else released


def _resources_root(rc: ResolvedConfig) -> Path:
    return Path(os.path.expanduser(rc.config.resources.dir))


# --------------------------------------------------------------------------- resources


@cli.command()
@click.argument("names", nargs=-1)
@click.option(
    "--list", "list_only", is_flag=True, help="List the resources ASEbind knows and what is fetched."
)
@click.option(
    "--register",
    "register_path",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help="Record a file obtained by hand (e.g. the CIS-BP E-score table) for the one NAME given.",
)
@click.option("--force", is_flag=True, help="Download again even if the files are present.")
@pass_state
def fetch(
    state: State, names: tuple[str, ...], list_only: bool, register_path: str | None, force: bool
) -> None:
    """Download resources into <resources.dir>/<name>/ with a manifest (URL, release, size, md5, sha256)."""
    from asebind.resources import fetch as F
    from asebind.resources.registry import RESOURCES

    root = _resources_root(state.resolved())
    if list_only or not names:
        click.echo(f"resources dir: {root}")
        for name, r in RESOURCES.items():
            man = F.manifest(name, root)
            state_txt = f"{man['mode']} {man['written'][:10]}" if man else "not fetched"
            click.echo(f"  {name:22} {state_txt:22} {r.description}")
        return
    try:
        if register_path:
            if len(names) != 1:
                raise click.UsageError("--register takes exactly one NAME")
            F.register(names[0], Path(register_path), root, log=click.echo)
            return
        for name in names:
            F.fetch(name, root, force=force, log=click.echo)
    except F.FetchError as e:
        raise click.ClickException(str(e)) from None


# --------------------------------------------------------------------------- model building (Phase 3)


@cli.group("model")
def model_group() -> None:
    """Build the ASEbind binding model: labels, features, evaluation, final training (Phase 3)."""


@model_group.command("escore-cache")
@click.option(
    "--table",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help="CIS-BP E-score table (default: the registered cisbp_escores_3.10 file).",
)
@pass_state
def model_escore_cache(state: State, table: str | None) -> None:
    """Convert the CIS-BP E-score text table to a memory-mapped matrix (once)."""
    from asebind.model.context import ESCORE_CACHE
    from asebind.motifs.escore import build_cache
    from asebind.resources.fetch import resource_file

    root = _resources_root(state.resolved())
    src = Path(table) if table else resource_file("cisbp_escores_3.10", root, "*")
    click.echo(f"building E-score cache from {src}")
    click.echo(str(build_cache(src, root / ESCORE_CACHE)))


@model_group.command("labels")
@click.option(
    "--adastra-tf-dir",
    type=click.Path(exists=True, file_okay=False),
    required=True,
    help="The TF/ folder of the unpacked ADASTRA release.",
)
@click.option("--out", type=click.Path(dir_okay=False), required=True, help="labels .tsv.gz")
@click.option("--fdr", type=float, default=0.05, show_default=True)
@click.option("--none-fdr", type=float, default=0.5, show_default=True)
@click.option("--min-cover", type=int, default=40, show_default=True)
@click.option("--none-per-asb", type=float, default=2.0, show_default=True)
@pass_state
def model_labels(
    state: State,
    adastra_tf_dir: str,
    out: str,
    fdr: float,
    none_fdr: float,
    min_cover: int,
    none_per_asb: float,
) -> None:
    """Gain / loss / none labels from ADASTRA for every TF with a motif."""
    from asebind.model.adastra import build_labels
    from asebind.model.context import load_motifs, uniprot_symbols

    rc = state.resolved()
    root = _resources_root(rc)
    tfs = set(load_motifs(root))
    lab, counts = build_labels(
        adastra_tf_dir,
        tfs,
        symbol_of=uniprot_symbols(root),
        fdr=fdr,
        none_fdr=none_fdr,
        min_cover=min_cover,
        none_per_asb=none_per_asb,
        log=click.echo,
    )
    outp = Path(out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    lab.to_csv(outp, sep="\t", index=False)
    counts.to_csv(outp.with_name("label_counts_per_tf.tsv"), sep="\t", index=False)
    click.echo(f"{len(lab)} rows, {lab['tf'].nunique()} TFs: {lab['label'].value_counts().to_dict()}")
    write_record(outp.parent, build_record(sys.argv, rc, resources=[Path(adastra_tf_dir)]))


def genome_for(rc: ResolvedConfig, build: str) -> Path:
    g = rc.config.resources.genome
    if g.fasta and g.build == build:
        return Path(os.path.expanduser(g.fasta))
    from asebind.resources.fetch import FetchError, resource_file

    name = {"GRCh37": "hg19", "GRCh38": "hg38"}[build]
    try:
        return resource_file(name, _resources_root(rc), "*.fa")
    except FetchError as e:
        raise click.ClickException(f"{e}; or set resources.genome.fasta") from None


@model_group.command("features")
@click.option("--labels", "labels_path", type=click.Path(exists=True, dir_okay=False), required=True)
@click.option("--build", type=click.Choice(["GRCh37", "GRCh38"]), default="GRCh38", show_default=True)
@click.option("--out", type=click.Path(dir_okay=False), required=True, help="labels + features .tsv.gz")
@click.option("--workers", type=int, default=1, show_default=True)
@pass_state
def model_features(state: State, labels_path: str, build: str, out: str, workers: int) -> None:
    """Our own features (PWM scan of every overlapping hit, both strands; E-scores) for labelled rows."""
    import pandas as pd

    from asebind.model import features as F
    from asebind.model.context import load_context
    from asebind.resources.genome import Fasta

    rc = state.resolved()
    lab = pd.read_csv(labels_path, sep="\t", dtype={"chrom": str})
    ctx = load_context(_resources_root(rc))
    click.echo(f"{len(lab)} rows; motifs for {len(ctx.motifs)} TFs; E-scores: {ctx.escores is not None}")
    with Fasta(genome_for(rc, build)) as g:
        seqs, match = F.flanks(g, lab)
    click.echo(f"reference allele matches the genome for {match.mean():.4%} of rows")
    X = F.build(lab, seqs, ctx, workers=workers, log=click.echo)
    res = pd.concat([lab.reset_index(drop=True), X.reset_index(drop=True)], axis=1)
    res["ref_matches_genome"] = match
    res.to_csv(out, sep="\t", index=False, float_format="%.5g")
    write_record(Path(out).parent, build_record(sys.argv, rc, resources=[Path(labels_path)]))
    click.echo(f"wrote {out}")


@model_group.command("add-features")
@click.option(
    "--data",
    "data_path",
    type=click.Path(exists=True, dir_okay=False),
    required=True,
    help="labels + features .tsv.gz (from `model features`)",
)
@click.option(
    "--set",
    "feature_set",
    type=click.Choice(["oth", "anc", "cons"]),
    required=True,
    help="oth: the other TFs' motifs at the SNP (I-35); anc: ancestral vs derived allele (I-32); "
    "cons: phyloP conservation (I-31). anc and cons: GRCh38",
)
@click.option("--build", type=click.Choice(["GRCh37", "GRCh38"]), default="GRCh38", show_default=True)
@click.option("--out", type=click.Path(dir_okay=False), required=True)
@click.option("--workers", type=int, default=1, show_default=True)
@pass_state
def model_add_features(
    state: State, data_path: str, feature_set: str, build: str, out: str, workers: int
) -> None:
    """Add an optional feature set to a features table (same rows, same order, new columns)."""
    import numpy as np
    import pandas as pd

    from asebind.model import features as F
    from asebind.model import other_motifs
    from asebind.model.context import load_motifs
    from asebind.resources.genome import Fasta

    rc = state.resolved()
    data = pd.read_csv(data_path, sep="\t", dtype={"chrom": str})
    root = _resources_root(rc)
    if feature_set == "oth":
        with Fasta(genome_for(rc, build)) as g:
            seqs, _ = F.flanks(g, data)
        X = other_motifs.build(data, seqs, load_motifs(root), workers=workers, log=click.echo)
    elif feature_set == "cons":
        from asebind.resources.conservation import conservation_features, open_tracks

        if build != "GRCh38":
            raise click.ClickException("conservation tracks are fetched for GRCh38 only")
        tracks = open_tracks(root)
        click.echo(f"conservation tracks: {', '.join(tracks)}")
        X = conservation_features(tracks, data)
        for bw in tracks.values():
            bw.close()
        click.echo(f"phyloP at the SNP known for {np.isfinite(X['p241_snp']).mean():.1%} (241-way) of rows")
    else:
        from asebind.resources.ancestral import Ancestral, ancestral_features

        if build != "GRCh38":
            raise click.ClickException("ancestral alleles are fetched for GRCh38 only")
        with Ancestral.from_resources(root) as anc:
            X = ancestral_features(anc, data)
        click.echo(f"ancestral allele known for {(X['anc_known'] > 0).mean():.1%} of rows")
    data = pd.concat([data.drop(columns=[c for c in X.columns if c in data]), X], axis=1)
    data.to_csv(out, sep="\t", index=False, float_format="%.5g")
    write_record(Path(out).parent, build_record(sys.argv, rc, resources=[Path(data_path)]))
    click.echo(f"wrote {out} (+{len(X.columns)} columns: {', '.join(X.columns)})")


def _load_data(path: str):
    import pandas as pd

    data = pd.read_csv(path, sep="\t", dtype={"chrom": str})
    return data[data["ref_matches_genome"].astype(bool)].reset_index(drop=True)


@model_group.command("evaluate")
@click.option("--data", "data_path", type=click.Path(exists=True, dir_okay=False), required=True)
@click.option("--out", type=click.Path(file_okay=False), required=True)
@click.option(
    "--models", "model_names", default="pwm_delta_lr,hgb,asebind,asebind_pwm_only", show_default=True
)
@click.option("--splits", "split_names", default="by_snp,by_chrom,by_tf", show_default=True)
@click.option("--seeds", default="0", show_default=True)
@click.option("--folds", "k", type=int, default=5, show_default=True)
@click.option(
    "--task", type=int, default=None, help="run only unit N (one split x fold x model; array task id)"
)
@click.option("--merge-only", is_flag=True, help="only merge finished units from <out>/parts")
@click.option("--count-units", is_flag=True, help="print the number of units and exit")
@pass_state
def model_evaluate(
    state: State,
    data_path: str,
    out: str,
    model_names: str,
    split_names: str,
    seeds: str,
    k: int,
    task: int | None,
    merge_only: bool,
    count_units: bool,
) -> None:
    """Grouped cross-validation of the ASEbind model against simpler models.

    Each (split, fold, model) unit is saved in <out>/parts when it finishes, so a rerun continues and the
    units can run as a SLURM array (--task), followed by --merge-only.
    """
    from asebind.model.train import eval_units, evaluate

    rc = state.resolved()
    data = _load_data(data_path)
    args = (_csv(model_names), _csv(split_names), [int(x) for x in _csv(seeds)], k)
    if count_units:
        click.echo(len(eval_units(data, *args)))
        return
    paths = evaluate(data, Path(out), *args, log=click.echo, task=task, merge_only=merge_only)
    if task is not None:
        return
    write_record(Path(out), build_record(sys.argv, rc, resources=[Path(data_path)]))
    for name, p in paths.items():
        click.echo(f"{name:16} {p}")


@model_group.command("train")
@click.option("--data", "data_path", type=click.Path(exists=True, dir_okay=False), required=True)
@click.option(
    "--out",
    type=click.Path(dir_okay=False),
    default=None,
    help="model .joblib (default <resources dir>/models/<model.name>/model.joblib)",
)
@click.option(
    "--model-type",
    default="asebind",
    show_default=True,
    help="asebind, or asebind+<set>[+<set>] with sets oth/anc/cons (the table must hold those columns)",
)
@pass_state
def model_train(state: State, data_path: str, out: str | None, model_type: str) -> None:
    """Train the final model on all labelled rows (calibrated on 5-fold out-of-fold predictions)."""
    from asebind.model.train import train_final

    rc = state.resolved()
    path = Path(out) if out else _resources_root(rc) / "models" / rc.config.model.name / "model.joblib"
    p = train_final(
        _load_data(data_path),
        path,
        info={"data": str(data_path), "model_name": rc.config.model.name},
        model=model_type,
    )
    write_record(path.parent, build_record(sys.argv, rc, resources=[Path(data_path)]))
    click.echo(f"wrote {p}")


# --------------------------------------------------------------------------- predict


@cli.command()
@click.argument("variants", type=click.Path(exists=True, dir_okay=False), required=False)
@click.option("--out", type=click.Path(file_okay=False), default=None, help="default: output.dir")
@click.option("--workers", type=int, default=None, help="default: executor.workers")
@pass_state
def predict(state: State, variants: str | None, out: str | None, workers: int | None) -> None:
    """Predict TF-binding changes (calibrated P(gain/loss/none)) for variants in a VCF or TSV."""
    from asebind.predict import run

    rc = state.resolved()
    cfg = rc.config
    path = variants or cfg.input.path
    if not path:
        raise click.UsageError("give VARIANTS or set input.path")
    if cfg.input.kind not in ("vcf", "gwas"):
        raise click.UsageError(f"input.kind {cfg.input.kind!r} is not supported yet; use a VCF or TSV")
    root = _resources_root(rc)
    model_path = Path(cfg.model.path) if cfg.model.path else _default_model(root, cfg.model.name)
    if not model_path.exists():
        raise click.ClickException(
            f"model not found: {model_path} (run `asebind fetch asebind_model`, set model.path, "
            "or train one with `asebind model train`)"
        )
    outdir = Path(out or cfg.output.dir)
    paths = run(
        Path(path),
        genome_for(rc, cfg.input.build),
        root,
        model_path,
        outdir,
        tfs=cfg.tfs.include,
        exclude=cfg.tfs.exclude,
        risk_allele_column=cfg.input.risk_allele_column,
        pwm_only_tier=cfg.tfs.pwm_only_tier,
        workers=workers or cfg.executor.workers,
        log=click.echo,
    )
    write_record(outdir, build_record(sys.argv, rc, resources=[Path(path), model_path]))
    for name, p in paths.items():
        click.echo(f"{name:12} {p}")


# --------------------------------------------------------------------------- ASE (Phase 5)


@cli.command()
@click.argument("counts", type=click.Path(exists=True, dir_okay=False), required=False)
@click.option("--out", type=click.Path(file_okay=False), default=None, help="default: output.dir")
@click.option(
    "--by", default="population", show_default=True, help="Column to test separately ('' for none)."
)
@click.option("--min-snv-reads", type=int, default=5, show_default=True)
@pass_state
def ase(state: State, counts: str | None, out: str | None, by: str, min_snv_reads: int) -> None:
    """Beta-binomial allelic-imbalance test from per-person (x SNV) counts.

    COUNTS: TSV with columns sample, role (case/control), k (reads on the copy of interest), n (reads on both
    copies), and optionally population and snv. Cases have mean fraction p; controls pin the overdispersion.
    """
    import pandas as pd

    from asebind.ase.betabinom import per_person, run

    rc = state.resolved()
    cfg = rc.config.ase
    path = counts or cfg.counts
    if not path:
        raise click.UsageError("give COUNTS or set ase.counts")
    df = pd.read_csv(path, sep="\t")
    need = {"sample", "role", "k", "n"}
    if not need <= set(df.columns):
        raise click.ClickException(f"{path}: needs columns {sorted(need)}")
    kw = {"min_snv_reads": min_snv_reads, "min_person_reads": cfg.min_depth}
    res = run(df, by=by or None, **kw)
    if cfg.model == "binomial":
        click.echo("note: ase.model=binomial ignores overdispersion; P values will be too small", err=True)
    outdir = Path(out or rc.config.output.dir)
    outdir.mkdir(parents=True, exist_ok=True)
    people = per_person(df, min_snv_reads, cfg.min_depth)
    res.to_csv(outdir / "ase_tests.tsv", sep="\t", index=False, float_format="%.6g")
    people.to_csv(outdir / "ase_per_person.tsv", sep="\t", index=False, float_format="%.6g")
    with pd.ExcelWriter(outdir / "ase_tests.xlsx") as xw:
        res.to_excel(xw, sheet_name="Tests", index=False)
        people.to_excel(xw, sheet_name="Per person", index=False)
    write_record(outdir, build_record(sys.argv, rc, resources=[Path(path)]))
    click.echo(
        res[["group", "cases", "controls", "p_hat", "ci_low", "ci_high", "p_value"]].to_string(index=False)
    )


# --------------------------------------------------------------------------- compare (I-36)


@cli.command()
@click.option(
    "--predictions",
    type=click.Path(exists=True, dir_okay=False),
    required=True,
    help="asebind predict output (asebind_predictions.tsv)",
)
@click.option(
    "--haplotypes",
    type=click.Path(exists=True, dir_okay=False),
    required=True,
    help="TSV: unit, id, copy_allele [, distance]: the allele on the copy of interest per variant",
)
@click.option(
    "--ase",
    "ase_path",
    type=click.Path(exists=True, dir_okay=False),
    required=True,
    help="TSV: unit and log2_ratio or p_hat [, p_value] (e.g. asebind ase output with a unit column)",
)
@click.option(
    "--tf-roles",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help="TSV: tf, role (activator/repressor); TFs without a role count as activators",
)
@click.option(
    "--distance-scale",
    type=float,
    default=None,
    help="weight exp(-|distance| / scale) when the haplotypes table has a distance column",
)
@click.option(
    "--min-score", type=float, default=0.0, show_default=True, help="|score| needed to predict a direction"
)
@click.option(
    "--alpha",
    type=float,
    default=0.05,
    show_default=True,
    help="ASE P value needed for a unit to count in the direction test (when p_value is given)",
)
@click.option("--out", type=click.Path(file_okay=False), default=None, help="default: output.dir")
@pass_state
def compare(
    state: State,
    predictions: str,
    haplotypes: str,
    ase_path: str,
    tf_roles: str | None,
    distance_scale: float | None,
    min_score: float,
    alpha: float,
    out: str | None,
) -> None:
    """Sum the predicted binding changes over each copy of interest and compare with its ASE (I-36).

    Reports concordance, never validation: binding is not expression (I-20)."""
    import pandas as pd

    from asebind import haplotype as H

    rc = state.resolved()
    rd = lambda p: pd.read_csv(p, sep="	")  # noqa: E731
    contrib, skipped = H.contributions(
        rd(predictions), rd(haplotypes), rd(tf_roles) if tf_roles else None, distance_scale
    )
    sc = H.scores(contrib)
    units, summary = H.compare(sc, rd(ase_path), min_score=min_score, alpha=alpha)
    outdir = Path(out or rc.config.output.dir)
    outdir.mkdir(parents=True, exist_ok=True)
    tables = {
        "compare_units": units,
        "compare_summary": summary,
        "haplotype_scores": sc,
        "haplotype_contributions": contrib,
        "skipped_variants": skipped,
    }
    for name, df in tables.items():
        df.to_csv(outdir / f"{name}.tsv", sep="	", index=False, float_format="%.6g")
    with pd.ExcelWriter(outdir / "compare.xlsx") as xw:
        pd.DataFrame(
            [
                ("What", "Predicted binding change summed over the copy of interest vs that copy's ASE."),
                (
                    "Score",
                    "sum of role x weight x (P(gain) - P(loss)) of the copy's allele, over variants and TFs",
                ),
                ("Role", "activator +1, repressor -1; TFs without a role are assumed activators"),
                ("Caution", "binding is not expression: concordance, not validation"),
            ],
            columns=["Item", "Meaning"],
        ).to_excel(xw, sheet_name="Read me", index=False)
        for name, df in tables.items():
            df.to_excel(xw, sheet_name=name[:31], index=False)
    write_record(
        outdir, build_record(sys.argv, rc, resources=[Path(predictions), Path(haplotypes), Path(ase_path)])
    )
    if len(skipped):
        click.echo(f"{skipped['id'].nunique()} variant(s) skipped (see skipped_variants.tsv)", err=True)
    for _, r in summary.iterrows():
        click.echo(f"{r['what']:36} {r['value']:.4g}")
