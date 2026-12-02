"""Layered configuration (docs/CONFIG.md).

Precedence, later wins: built-in defaults < YAML file < environment ``ASEBIND_<SECTION>__<KEY>``
< command line.
Every leaf value remembers which layer set it, so ``asebind config show`` can say where it came from.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

ENV_PREFIX = "ASEBIND_"
DEFAULT_SOURCE = "default"


# --------------------------------------------------------------------------- schema


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class InputConfig(_Strict):
    kind: Literal["vcf", "rsid", "gwas", "sequences"] = "vcf"
    path: str | None = None
    risk_allele_column: str | None = None
    build: Literal["GRCh37", "GRCh38"] = "GRCh37"
    window: int = Field(51, ge=9, le=1001)

    @field_validator("window")
    @classmethod
    def _odd_window(cls, v: int) -> int:
        if v % 2 == 0:
            raise ValueError("window must be odd so the variant sits in the centre")
        return v


class TfsConfig(_Strict):
    include: Literal["all"] | list[str] | str = "all"
    exclude: list[str] = Field(default_factory=list)
    group_by_motif: bool = True
    pwm_only_tier: bool = True


class ModelConfig(_Strict):
    name: str = "asebind-v2-oth"
    # trained model (.joblib); default <resources dir>/models/<name>/model.joblib, else the released model fetched
    # with `asebind fetch asebind_model` (<resources dir>/asebind_model/model.joblib)
    path: str | None = None
    both_orders: bool = True
    calibrated: bool = True
    min_motif_p: float = Field(0.01, gt=0, le=1)


class ContextConfig(_Strict):
    cell_type: str | None = None
    chromatin_bed: str | None = None


class AseConfig(_Strict):
    counts: str | None = None
    reads: str | list[str] | None = None
    genotypes: str | None = None
    min_depth: int = Field(10, ge=1)
    model: Literal["beta_binomial", "binomial"] = "beta_binomial"


class BenchmarkConfig(_Strict):
    snpebot_dir: str | None = None


class ToolConfig(_Strict):
    """How to find one external tool; the first method that works is used.

    Order: path, module, conda, container, PATH.
    """

    path: str | None = None
    module: str | None = None
    conda_env: str | None = None
    container: str | None = None
    executable: str | None = None  # name of the executable if it differs from the tool key
    version_args: list[str] = Field(default_factory=lambda: ["--version"])


def _default_tools() -> dict[str, ToolConfig]:
    return {
        "fimo": ToolConfig(module="meme/5.1.1"),
        "bedtools": ToolConfig(),
        "samtools": ToolConfig(),
    }


class SlurmConfig(_Strict):
    account: str | None = None
    partition: str | None = None
    time: str = "02:00:00"
    mem: str = "8G"
    cpus: int = Field(4, ge=1)
    array_chunk: int = Field(20, ge=1)
    extra: list[str] = Field(default_factory=list)


class ExecutorConfig(_Strict):
    kind: Literal["local", "slurm"] = "local"
    workers: int = Field(4, ge=1)
    slurm: SlurmConfig = Field(default_factory=SlurmConfig)


class GenomeConfig(_Strict):
    build: Literal["GRCh37", "GRCh38"] = "GRCh37"
    fasta: str | None = None


class ResourcesConfig(_Strict):
    dir: str = "~/.cache/asebind"
    cisbp_release: str = "3.10"
    genome: GenomeConfig = Field(default_factory=GenomeConfig)


class OutputConfig(_Strict):
    dir: str = "results"
    formats: list[Literal["tsv", "xlsx"]] = Field(default_factory=lambda: ["tsv", "xlsx"])
    plots: bool = True


class AsebindConfig(_Strict):
    input: InputConfig = Field(default_factory=InputConfig)
    tfs: TfsConfig = Field(default_factory=TfsConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    context: ContextConfig = Field(default_factory=ContextConfig)
    ase: AseConfig = Field(default_factory=AseConfig)
    benchmark: BenchmarkConfig = Field(default_factory=BenchmarkConfig)
    tools: dict[str, ToolConfig] = Field(default_factory=_default_tools)
    executor: ExecutorConfig = Field(default_factory=ExecutorConfig)
    resources: ResourcesConfig = Field(default_factory=ResourcesConfig)
    tmp_dir: str | None = None
    output: OutputConfig = Field(default_factory=OutputConfig)


# --------------------------------------------------------------------------- loading


class ConfigError(Exception):
    """A configuration problem the user must fix; the message names the layer that caused it."""


@dataclass
class ResolvedConfig:
    config: AsebindConfig
    sources: dict[str, str]  # dotted leaf key -> layer that set it
    yaml_path: Path | None = None
    layers: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return self.config.model_dump(mode="json")

    def leaves(self) -> list[tuple[str, Any, str]]:
        """(dotted key, value, source) for every leaf, in schema order."""
        out = []
        for key, value in _flatten(self.as_dict()):
            out.append((key, value, self._source_of(key)))
        return out

    def _source_of(self, key: str) -> str:
        # A list or dict set as a whole is recorded at its own key; a leaf inside inherits it.
        parts = key.split(".")
        for i in range(len(parts), 0, -1):
            src = self.sources.get(".".join(parts[:i]))
            if src is not None:
                return src
        return DEFAULT_SOURCE


def _flatten(d: Mapping[str, Any], prefix: str = "") -> Iterable[tuple[str, Any]]:
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, Mapping) and v:
            yield from _flatten(v, key + ".")
        else:
            yield key, v


def _merge(
    base: dict[str, Any], overlay: Mapping[str, Any], sources: dict[str, str], label: str, prefix: str = ""
) -> None:
    """Merge ``overlay`` into ``base`` in place. Mappings merge key by key; everything else replaces."""
    for k, v in overlay.items():
        key = f"{prefix}{k}"
        if isinstance(v, Mapping) and isinstance(base.get(k), dict):
            _merge(base[k], v, sources, label, key + ".")
        elif isinstance(v, Mapping):
            base[k] = {}
            if not v:
                sources[key] = label
            _merge(base[k], v, sources, label, key + ".")
        else:
            # clear stale sources of a subtree this value replaces
            for old in [s for s in sources if s.startswith(key + ".")]:
                del sources[old]
            base[k] = v
            sources[key] = label


def parse_value(text: str) -> Any:
    """Parse a command-line or environment value as YAML (``null``, ``4``, ``[a, b]``); times stay text."""
    if ":" in text and not text.lstrip().startswith(("[", "{")):
        return text  # "02:00:00" would otherwise become a base-60 integer, "C:/x" a mapping
    try:
        return yaml.safe_load(text) if text.strip() else ""
    except yaml.YAMLError:
        return text


def _nest(dotted: str, value: Any) -> dict[str, Any]:
    parts = [p for p in dotted.split(".") if p]
    if not parts:
        raise ConfigError(f"empty key in override {dotted!r}")
    out: dict[str, Any] = {}
    cur = out
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    cur[parts[-1]] = value
    return out


def parse_assignment(text: str) -> tuple[str, Any]:
    if "=" not in text:
        raise ConfigError(f"expected KEY=VALUE, got {text!r}")
    key, value = text.split("=", 1)
    return key.strip(), parse_value(value)


def env_overrides(environ: Mapping[str, str]) -> list[tuple[str, str, Any]]:
    """(env var name, dotted key, value) for every ``ASEBIND_*`` variable."""
    out = []
    for name in sorted(environ):
        if not name.upper().startswith(ENV_PREFIX):
            continue
        rest = name[len(ENV_PREFIX) :]
        if not rest:
            continue
        dotted = ".".join(p.lower() for p in rest.split("__"))
        out.append((name, dotted, parse_value(environ[name])))
    return out


def find_yaml(explicit: str | Path | None, cwd: Path | None = None, home: Path | None = None) -> Path | None:
    if explicit is not None:
        p = Path(explicit).expanduser()
        if not p.is_file():
            raise ConfigError(f"config file not found: {p}")
        return p
    cwd = cwd or Path.cwd()
    home = home or Path.home()
    for cand in (cwd / "asebind.yaml", home / ".config" / "asebind" / "config.yaml"):
        if cand.is_file():
            return cand
    return None


def load_yaml(path: Path) -> dict[str, Any]:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise ConfigError(f"cannot parse {path}: {e}") from e
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping, got {type(data).__name__}")
    return data


def tool_overrides(tools: Iterable[str] = (), tool_modules: Iterable[str] = ()) -> list[tuple[str, Any]]:
    """``--tool fimo=/path`` and ``--tool-module fimo=meme/5.1.1`` as dotted assignments."""
    out: list[tuple[str, Any]] = []
    for flag, field_name, items in (("--tool", "path", tools), ("--tool-module", "module", tool_modules)):
        for item in items:
            if "=" not in item:
                raise ConfigError(f"{flag} expects NAME=VALUE, got {item!r}")
            name, value = item.split("=", 1)
            out.append((f"tools.{name.strip()}.{field_name}", value.strip()))
    return out


def resolve(
    config_path: str | Path | None = None,
    sets: Iterable[str] = (),
    tools: Iterable[str] = (),
    tool_modules: Iterable[str] = (),
    environ: Mapping[str, str] | None = None,
    cwd: Path | None = None,
    home: Path | None = None,
) -> ResolvedConfig:
    """Build the configuration from every layer and validate it."""
    environ = os.environ if environ is None else environ
    data: dict[str, Any] = AsebindConfig().model_dump(mode="json")
    sources: dict[str, str] = {}
    layers = [DEFAULT_SOURCE]

    yaml_path = find_yaml(config_path, cwd=cwd, home=home)
    if yaml_path is not None:
        label = f"yaml:{yaml_path}"
        _merge(data, load_yaml(yaml_path), sources, label)
        layers.append(label)

    for name, dotted, value in env_overrides(environ):
        _merge(data, _nest(dotted, value), sources, f"env:{name}")
        layers.append(f"env:{name}")

    cli_items: list[tuple[str, Any]] = [parse_assignment(s) for s in sets]
    cli_items += tool_overrides(tools, tool_modules)
    for dotted, value in cli_items:
        _merge(data, _nest(dotted, value), sources, "cli")
    if cli_items:
        layers.append("cli")

    try:
        cfg = AsebindConfig.model_validate(data)
    except ValidationError as e:
        lines = []
        for err in e.errors():
            key = ".".join(str(x) for x in err["loc"])
            src = ResolvedConfig(AsebindConfig(), sources)._source_of(key)
            lines.append(f"  {key}: {err['msg']}  [set by {src}]")
        raise ConfigError("invalid configuration:\n" + "\n".join(lines)) from None
    return ResolvedConfig(config=cfg, sources=sources, yaml_path=yaml_path, layers=layers)


def example_yaml() -> str:
    """The commented example configuration shipped with the package."""
    return resources.files("asebind").joinpath("data/asebind.example.yaml").read_text(encoding="utf-8")
