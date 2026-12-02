"""Run record written next to every output (I-4): config, tools, resources, packages, platform."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from collections.abc import Iterable, Sequence
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

from asebind import __version__
from asebind.config import ResolvedConfig
from asebind.tools import ResolvedTool

RECORD_NAME = "asebind_run.json"

# Packages whose versions can change numbers; recorded when installed.
TRACKED_PACKAGES = (
    "asebind",
    "click",
    "pydantic",
    "PyYAML",
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "statsmodels",
    "openpyxl",
    "matplotlib",
    "pysam",
    "tensorflow",
    "torch",
)


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def resource_entry(p: Path) -> dict[str, Any]:
    """A file: size and sha256. A folder: file count, total size and sha256 of its sorted (name, size) listing."""
    if p.is_dir():
        files = sorted(f for f in p.rglob("*") if f.is_file())
        listing = "".join(f"{f.relative_to(p).as_posix()}\t{f.stat().st_size}\n" for f in files)
        return {
            "path": str(p),
            "kind": "folder",
            "files": len(files),
            "bytes": sum(f.stat().st_size for f in files),
            "listing_sha256": hashlib.sha256(listing.encode()).hexdigest(),
        }
    return {"path": str(p), "bytes": p.stat().st_size, "sha256": sha256(p)}


def package_versions(names: Iterable[str] = TRACKED_PACKAGES) -> dict[str, str]:
    out = {}
    for name in names:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return out


def build_record(
    command: Sequence[str],
    resolved: ResolvedConfig,
    tools: Iterable[ResolvedTool] = (),
    resources: Iterable[Path] = (),
) -> dict[str, Any]:
    return {
        "asebind_version": __version__,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": list(command),
        "config_file": str(resolved.yaml_path) if resolved.yaml_path else None,
        "config_layers": resolved.layers,
        "config": resolved.as_dict(),
        "config_sources": {k: src for k, _, src in resolved.leaves() if src != "default"},
        "tools": [
            {
                "name": t.name,
                "found": t.found,
                "method": t.method,
                "executable": t.executable,
                "version": t.version,
            }
            for t in tools
        ],
        "resources": [resource_entry(Path(p)) for p in resources],
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": package_versions(),
    }


def write_record(outdir: Path, record: dict[str, Any], name: str = RECORD_NAME) -> Path:
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / name
    path.write_text(json.dumps(record, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return path
