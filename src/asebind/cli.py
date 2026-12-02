"""Command line: ``asebind doctor | fetch | predict | ase | compare | report | benchmark | config``."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import click
import yaml

from asebind import __version__
from asebind.config import ConfigError, ResolvedConfig, example_yaml, resolve
from asebind.runrecord import build_record, package_versions, write_record
from asebind.tools import resolve_all

DEFAULT_MODELS = (
    "lr_delta_motif",
    "lr_delta_escore",
    "lr_engineered",
    "hgb_engineered",
    "hgb_engineered+antisym",
    "cnn_snpebot",
)  # kept here so `asebind --help` does not import scikit-learn; must match benchmark.models.DEFAULT_MODELS
SPLITS = ("snpebot_random", "random_row", "by_snp", "by_tf", "by_chrom", "by_cell_line")


class State:
    def __init__(
        self, config: str | None, sets: tuple[str, ...], tools: tuple[str, ...], tool_modules: tuple[str, ...]
    ) -> None:
        self.config_path = config
        self.sets = sets
        self.tools = tools
        self.tool_modules = tool_modules
        self._resolved: ResolvedConfig | None = None

    def resolved(self) -> ResolvedConfig:
        if self._resolved is None:
            try:
                self._resolved = resolve(self.config_path, self.sets, self.tools, self.tool_modules)
            except ConfigError as e:
                raise click.ClickException(str(e)) from None
        return self._resolved


pass_state = click.make_pass_decorator(State)


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(__version__, prog_name="asebind")
@click.option(
    "--config",
    "config",
    type=click.Path(dir_okay=False),
    default=None,
    help="YAML config (default: ./asebind.yaml, then ~/.config/asebind/config.yaml).",
)
@click.option(
    "--set",
    "sets",
    multiple=True,
    metavar="KEY=VALUE",
    help="Override any config value, e.g. --set executor.kind=slurm (repeatable).",
)
@click.option(
    "--tool",
    "tools",
    multiple=True,
    metavar="NAME=PATH",
    help="Executable or bin directory for a tool, e.g. --tool fimo=/opt/meme/bin/fimo.",
)
@click.option(
    "--tool-module",
    "tool_modules",
    multiple=True,
    metavar="NAME=MODULE",
    help="HPC module providing a tool, e.g. --tool-module fimo=meme/5.1.1.",
)
@click.pass_context
def cli(
    ctx: click.Context,
    config: str | None,
    sets: tuple[str, ...],
    tools: tuple[str, ...],
    tool_modules: tuple[str, ...],
) -> None:
    """ASEbind: predict variant effects on TF binding and test them against allele-specific expression."""
    ctx.obj = State(config, sets, tools, tool_modules)


# --------------------------------------------------------------------------- config


@cli.group("config")
def config_group() -> None:
    """Show or create the configuration."""


@config_group.command("show")
@click.option("--format", "fmt", type=click.Choice(["table", "yaml"]), default="table", show_default=True)
@pass_state
def config_show(state: State, fmt: str) -> None:
    """Print the resolved configuration and where each value came from."""
    rc = state.resolved()
    if fmt == "yaml":
        click.echo(yaml.safe_dump(rc.as_dict(), sort_keys=False).rstrip())
        return
    click.echo(f"# layers: {' < '.join(rc.layers)}")
    rows = [(k, _fmt(v), src) for k, v, src in rc.leaves()]
    w = max(len(k) for k, _, _ in rows)
    wv = min(max(len(v) for _, v, _ in rows), 50)
    for k, v, src in rows:
        click.echo(f"{k:<{w}}  {v:<{wv}}  [{src}]")


def _fmt(v: Any) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return str(v).lower()
    return str(v)


@config_group.command("init")
@click.argument("path", type=click.Path(dir_okay=False), default="asebind.yaml")
@click.option("--force", is_flag=True, help="Overwrite an existing file.")
def config_init(path: str, force: bool) -> None:
    """Write the commented example configuration to PATH (default ./asebind.yaml)."""
    p = Path(path)
    if p.exists() and not force:
        raise click.ClickException(f"{p} exists; use --force to overwrite")
    p.write_text(example_yaml(), encoding="utf-8")
    click.echo(f"wrote {p}")


# --------------------------------------------------------------------------- doctor


@cli.command()
@click.option(
    "--out",
    type=click.Path(file_okay=False),
    default=None,
    help="Also write a run record (asebind_run.json) to this directory.",
)
@click.option("--strict", is_flag=True, help="Exit with status 1 if any configured tool is missing.")
@pass_state
def doctor(state: State, out: str | None, strict: bool) -> None:
    """Check Python, packages, directories and every external tool in the config."""
    rc = state.resolved()
    cfg = rc.config
    problems = 0

    click.echo(f"asebind {__version__}  python {sys.version.split()[0]}  ({sys.platform})")
    click.echo(f"config: {rc.yaml_path or 'none (defaults)'}")

    click.echo("\npackages")
    for name, ver in package_versions().items():
        click.echo(f"  {name:<14} {ver}")

    click.echo("\ndirectories")
    for label, raw in (
        ("resources.dir", cfg.resources.dir),
        ("tmp_dir", cfg.tmp_dir or tempfile.gettempdir()),
        ("output.dir", cfg.output.dir),
    ):
        ok, msg = _dir_status(Path(os.path.expandvars(raw)).expanduser())
        problems += 0 if ok else 1
        click.echo(f"  {'ok  ' if ok else 'WARN'} {label:<14} {msg}")

    click.echo("\ntools")
    resolved_tools = resolve_all(cfg.tools)
    missing = 0
    for t in resolved_tools:
        if t.found:
            click.echo(
                f"  ok   {t.name:<10} via {t.method:<9} {t.executable}  {t.version or '(version unknown)'}"
            )
        else:
            missing += 1
            click.echo(f"  MISS {t.name:<10} " + "; ".join(t.tried))

    if out:
        rec = build_record(sys.argv, rc, resolved_tools)
        click.echo(f"\nrun record: {write_record(Path(out), rec)}")

    click.echo(f"\n{missing} tool(s) missing, {problems} directory warning(s)")
    if strict and missing:
        sys.exit(1)


def _dir_status(p: Path) -> tuple[bool, str]:
    if p.is_dir():
        return (os.access(p, os.W_OK), f"{p} ({'writable' if os.access(p, os.W_OK) else 'NOT writable'})")
    parent = next((a for a in p.parents if a.exists()), None)
    if parent is not None and os.access(parent, os.W_OK):
        return True, f"{p} (will be created)"
    return False, f"{p} (cannot be created)"


# --------------------------------------------------------------------------- later phases

_PLANNED = {
    "report": ("Joint per-locus report.", "Phase 5"),
}


def _planned(name: str, help_text: str, phase: str) -> click.Command:
    @click.command(
        name,
        help=f"{help_text} (not implemented yet: {phase})",
        context_settings={"ignore_unknown_options": True, "allow_extra_args": True},
    )
    def cmd() -> None:
        click.echo(f"asebind {name}: not implemented yet ({phase})", err=True)
        sys.exit(2)

    return cmd


for _name, (_help, _phase) in _PLANNED.items():
    cli.add_command(_planned(_name, _help, _phase))


@cli.group()
def benchmark() -> None:
    """Honest re-test of SNPeBoT-style models (Phase 2)."""


@benchmark.command("retest")
@click.option(
    "--data",
    "processed",
    type=click.Path(exists=True, dir_okay=False),
    required=True,
    help="SNPeBoT Processed_ASB_data.csv (read only; never copied into the repository).",
)
@click.option(
    "--sequences",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help="ASB_sequences.tsv, used for cell lines (enables the by_cell_line split).",
)
@click.option("--out", type=click.Path(file_okay=False), required=True)
@click.option(
    "--models",
    "model_names",
    default=",".join(DEFAULT_MODELS),
    show_default=True,
    help="Comma-separated; add +antisym to a name for the antisymmetric version.",
)
@click.option("--splits", "split_names", default=",".join(SPLITS), show_default=True)
@click.option("--seeds", default="0", show_default=True, help="Comma-separated split seeds.")
@click.option("--folds", "k", type=int, default=5, show_default=True)
@click.option("--cnn-epochs", type=int, default=40, show_default=True)
@pass_state
def benchmark_retest(
    state: State,
    processed: str,
    sequences: str | None,
    out: str,
    model_names: str,
    split_names: str,
    seeds: str,
    k: int,
    cnn_epochs: int,
) -> None:
    """Every model on every split (random as published, and grouped by SNP, TF, chromosome, cell line)."""
    from asebind.benchmark.retest import run

    rc = state.resolved()
    outdir = Path(out)
    paths = run(
        Path(processed),
        Path(sequences) if sequences else None,
        outdir,
        model_names=_csv(model_names),
        split_names=_csv(split_names),
        seeds=[int(x) for x in _csv(seeds)],
        k=k,
        cnn_epochs=cnn_epochs,
        log=click.echo,
    )
    res = [Path(processed)] + ([Path(sequences)] if sequences else [])
    write_record(outdir, build_record(sys.argv, rc, resources=res))
    for name, p in paths.items():
        click.echo(f"{name:12} {p}")


def _csv(text: str) -> list[str]:
    return [x.strip() for x in text.split(",") if x.strip()]


def main() -> None:
    cli(prog_name="asebind")


# fetch / model / predict live in cli_model.py; importing it registers them on `cli`
from asebind import cli_model  # noqa: E402, F401
