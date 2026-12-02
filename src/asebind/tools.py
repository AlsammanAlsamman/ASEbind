"""Locate external tools (FIMO, bedtools, samtools ...) from the configuration (docs/CONFIG.md, I-25).

Order tried for each tool: explicit ``path`` -> HPC ``module`` -> ``conda_env`` -> ``container`` -> ``PATH``.
The first method that yields a working executable is used; ``asebind doctor`` reports which one and why the
others were skipped. No cluster path is hard-coded here: everything comes from the config.
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from asebind.config import ToolConfig

Runner = Callable[[Sequence[str], float], "subprocess.CompletedProcess[str]"]

# Child Python processes must not inherit a module-set PYTHONPATH (it breaks venvs on our cluster).
CLEAN_PYTHON_ENV = "unset PYTHONPATH PYTHONHOME"


def default_runner(cmd: Sequence[str], timeout: float) -> subprocess.CompletedProcess[str]:
    return subprocess.run(list(cmd), capture_output=True, text=True, timeout=timeout, check=False)


@dataclass
class ResolvedTool:
    name: str
    found: bool
    method: str | None = None  # path | module | conda | container | PATH
    executable: str | None = None
    prefix: list[str] = field(default_factory=list)  # argv prefix for module/conda/container
    setup: str = ""  # shell commands run before the tool (module method only)
    version: str | None = None
    tried: list[str] = field(default_factory=list)  # one line per method tried

    def argv(self, args: Sequence[str]) -> list[str]:
        """Full command line to run this tool with ``args``."""
        if not self.found or self.executable is None:
            raise RuntimeError(f"tool {self.name!r} was not found: " + "; ".join(self.tried))
        if self.method == "module":
            cmd = " ".join(shlex.quote(a) for a in [self.executable, *args])
            return [*self.prefix, f"{self.setup} && {cmd}"]
        return [*self.prefix, self.executable, *args]


def _first_line(text: str) -> str | None:
    for line in text.splitlines():
        line = line.strip()
        if line:
            return line[:200]
    return None


def _version(argv: list[str], runner: Runner, timeout: float) -> str | None:
    try:
        cp = runner(argv, timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return _first_line(cp.stdout) or _first_line(cp.stderr)


def _from_path(spec: str, exe: str) -> str | None:
    p = Path(spec).expanduser()
    if p.is_dir():
        for cand in (p / exe, p / f"{exe}.exe"):
            if cand.is_file():
                return str(cand)
        return None
    return str(p) if p.is_file() else None


def resolve_tool(
    name: str,
    cfg: ToolConfig,
    runner: Runner = default_runner,
    which: Callable[[str], str | None] = shutil.which,
    timeout: float = 30.0,
) -> ResolvedTool:
    exe = cfg.executable or name
    res = ResolvedTool(name=name, found=False)

    # 1. explicit path
    if cfg.path:
        hit = _from_path(cfg.path, exe)
        if hit:
            res.found, res.method, res.executable = True, "path", hit
            res.version = _version([hit, *cfg.version_args], runner, timeout)
            return res
        res.tried.append(f"path: {cfg.path} has no {exe} executable")

    # 2. HPC environment module, loaded in a login shell for this subprocess only
    if cfg.module:
        bash = which("bash")
        if bash is None:
            res.tried.append(f"module {cfg.module}: no bash to run `module load`")
        else:
            script = f"{CLEAN_PYTHON_ENV}; module load {shlex.quote(cfg.module)}"
            try:
                cp = runner([bash, "-lc", f"{script} && command -v {shlex.quote(exe)}"], timeout)
                where = _first_line(cp.stdout) if cp.returncode == 0 else None
            except (OSError, subprocess.TimeoutExpired) as e:
                where = None
                res.tried.append(f"module {cfg.module}: {e}")
            if where:
                res.found, res.method, res.executable = True, "module", exe
                res.prefix = [bash, "-lc"]
                res.setup = script
                res.version = _version(res.argv(cfg.version_args), runner, timeout)
                res.tried.append(f"module {cfg.module}: {where}")
                return res
            if not any(t.startswith(f"module {cfg.module}") for t in res.tried):
                res.tried.append(f"module {cfg.module}: `module load` failed or {exe} not on PATH after it")

    # 3. conda environment (name or prefix)
    if cfg.conda_env:
        conda = which("conda") or which("mamba")
        if conda is None:
            res.tried.append(f"conda_env {cfg.conda_env}: conda not found")
        else:
            flag = "-p" if ("/" in cfg.conda_env or os.sep in cfg.conda_env) else "-n"
            prefix = [conda, "run", flag, cfg.conda_env]
            version = _version([*prefix, exe, *cfg.version_args], runner, timeout)
            if version is not None:
                res.found, res.method, res.executable, res.prefix, res.version = (
                    True,
                    "conda",
                    exe,
                    prefix,
                    version,
                )
                return res
            res.tried.append(f"conda_env {cfg.conda_env}: {exe} did not run")

    # 4. container image (apptainer / singularity / docker)
    if cfg.container:
        engine = which("apptainer") or which("singularity") or which("docker")
        if engine is None:
            res.tried.append(f"container {cfg.container}: no apptainer, singularity or docker")
        else:
            is_docker = Path(engine).stem.lower() == "docker"
            prefix = [engine, "run", "--rm", cfg.container] if is_docker else [engine, "exec", cfg.container]
            version = _version([*prefix, exe, *cfg.version_args], runner, timeout)
            if version is not None:
                res.found, res.method, res.executable, res.prefix, res.version = (
                    True,
                    "container",
                    exe,
                    prefix,
                    version,
                )
                return res
            res.tried.append(f"container {cfg.container}: {exe} did not run")

    # 5. PATH
    hit = which(exe)
    if hit:
        res.found, res.method, res.executable = True, "PATH", hit
        res.version = _version([hit, *cfg.version_args], runner, timeout)
        return res
    res.tried.append(f"PATH: {exe} not found")
    return res


def resolve_all(tools: dict[str, ToolConfig], **kw) -> list[ResolvedTool]:
    return [resolve_tool(name, cfg, **kw) for name, cfg in tools.items()]
