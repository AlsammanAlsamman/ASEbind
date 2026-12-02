"""Download resources into ``<root>/<name>/`` and write a manifest (I-3).

Every file: URL, size, sha256 (and the provider's md5, which is checked when known), date, release, licence.
Downloaded archives are untrusted: zip members are checked against path traversal before extraction, and nothing
downloaded is ever imported or executed.
"""

from __future__ import annotations

import datetime as _dt
import gzip
import hashlib
import json
import shutil
import tarfile
import urllib.request
import zipfile
from collections.abc import Callable
from pathlib import Path, PurePosixPath

from asebind import __version__
from asebind.resources.registry import RESOURCES, FileSpec, Resource

CHUNK = 1 << 20
MANIFEST = "manifest.json"


class FetchError(RuntimeError):
    pass


def _filename(url: str) -> str:
    parts = PurePosixPath(url.split("?")[0]).parts
    return parts[-2] if parts[-1] == "content" else parts[-1]  # Zenodo: .../files/<name>/content


def file_hashes(path: Path) -> tuple[str, str]:
    md5, sha = hashlib.md5(), hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(CHUNK):
            md5.update(block)
            sha.update(block)
    return md5.hexdigest(), sha.hexdigest()


def _download(url: str, dest: Path, log: Callable[[str], None]) -> None:
    tmp = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": f"asebind/{__version__}"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done, next_report = 0, 0.0
        while block := resp.read(CHUNK):
            out.write(block)
            done += len(block)
            if total and done / total >= next_report:
                log(f"  {dest.name}: {done / 1e6:,.0f} / {total / 1e6:,.0f} MB")
                next_report += 0.25
    tmp.replace(dest)


def safe_unzip(archive: Path, outdir: Path) -> list[str]:
    outdir = outdir.resolve()
    names = []
    with zipfile.ZipFile(archive) as zf:
        for m in zf.infolist():
            target = (outdir / m.filename).resolve()
            if outdir not in target.parents and target != outdir:
                raise FetchError(f"{archive}: member {m.filename!r} would be written outside {outdir}")
            if m.is_dir():
                continue
            names.append(m.filename)
        zf.extractall(outdir, members=[m for m in zf.infolist() if not m.is_dir()])
    return names


def safe_untar(archive: Path, outdir: Path) -> list[str]:
    """Extract regular files only (no links or devices), each inside ``outdir``."""
    outdir = outdir.resolve()
    names = []
    with tarfile.open(archive, "r:*") as tf:
        members = []
        for m in tf.getmembers():
            if m.isdir():
                continue
            if not m.isfile():
                raise FetchError(f"{archive}: member {m.name!r} is not a regular file")
            target = (outdir / m.name).resolve()
            if outdir not in target.parents:
                raise FetchError(f"{archive}: member {m.name!r} would be written outside {outdir}")
            members.append(m)
            names.append(m.name)
        for m in members:
            target = outdir / m.name
            target.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(m)
            assert src is not None
            with src, open(target, "wb") as fo:
                shutil.copyfileobj(src, fo, CHUNK)
    return names


def _gunzip(src: Path) -> Path:
    dest = src.with_suffix("")
    with gzip.open(src, "rb") as fi, open(dest.with_name(dest.name + ".part"), "wb") as fo:
        shutil.copyfileobj(fi, fo, CHUNK)
    dest.with_name(dest.name + ".part").replace(dest)
    return dest


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _write_manifest(rdir: Path, res: Resource, entries: list[dict], mode: str) -> Path:
    man = {
        "resource": res.name,
        "description": res.description,
        "release": res.release,
        "licence": res.licence,
        "mode": mode,
        "asebind_version": __version__,
        "written": _now(),
        "files": entries,
    }
    p = rdir / MANIFEST
    p.write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    return p


def fetch(
    name: str, root: Path, force: bool = False, log: Callable[[str], None] = print, keep_archive: bool = True
) -> Path:
    """Download one resource (skipping files whose recorded checksum still matches) and write its manifest."""
    if name not in RESOURCES:
        raise FetchError(f"unknown resource {name!r}; known: {', '.join(RESOURCES)}")
    res = RESOURCES[name]
    if not res.files:
        raise FetchError(f"{name}: no direct download ({res.note}). Use --register PATH.")
    rdir = root / name
    rdir.mkdir(parents=True, exist_ok=True)
    entries = []
    for spec in res.files:
        entries.append(_fetch_file(spec, rdir, force, log, keep_archive))
    p = _write_manifest(rdir, res, entries, "download")
    log(f"{name}: manifest {p}")
    return rdir


def _fetch_file(spec: FileSpec, rdir: Path, force: bool, log: Callable[[str], None], keep: bool) -> dict:
    dest = rdir / _filename(spec.url)
    if force or not dest.exists():
        log(f"downloading {spec.url}")
        _download(spec.url, dest, log)
    else:
        log(f"{dest.name}: already present, checking")
    md5, sha = file_hashes(dest)
    if spec.md5 and md5 != spec.md5:
        bad = dest.with_name(dest.name + ".bad_md5")
        dest.replace(bad)
        raise FetchError(f"{dest.name}: md5 {md5} != published {spec.md5} (kept as {bad.name})")
    entry = {
        "url": spec.url,
        "file": dest.name,
        "bytes": dest.stat().st_size,
        "md5": md5,
        "md5_published": spec.md5,
        "sha256": sha,
        "downloaded": _now(),
    }
    if spec.unpack == "gunzip":
        out = dest.with_suffix("")
        if force or not out.exists():
            log(f"  unpacking {dest.name}")
            out = _gunzip(dest)
        entry["unpacked"] = [out.name]
        if out.suffix in (".fa", ".fasta"):
            from asebind.resources.genome import build_fai

            fai = build_fai(out)
            entry["index"] = fai.name
        if not keep:
            dest.unlink()
    elif spec.unpack == "unzip":
        log(f"  extracting {dest.name}")
        entry["unpacked_count"] = len(safe_unzip(dest, rdir))
    elif spec.unpack == "untar":
        log(f"  extracting {dest.name}")
        names = safe_untar(dest, rdir)
        entry["unpacked_count"] = len(names)
        entry["unpacked_dirs"] = sorted({PurePosixPath(n).parts[0] for n in names if "/" in n})
    return entry


def register(name: str, path: Path, root: Path, log: Callable[[str], None] = print) -> Path:
    """Record a file that was obtained by hand (e.g. the CIS-BP E-score table) without copying it."""
    if name not in RESOURCES:
        raise FetchError(f"unknown resource {name!r}")
    path = Path(path)
    if not path.is_file():
        raise FetchError(f"{path}: not a file")
    rdir = root / name
    rdir.mkdir(parents=True, exist_ok=True)
    log(f"hashing {path}")
    md5, sha = file_hashes(path)
    entry = {"path": str(path), "bytes": path.stat().st_size, "md5": md5, "sha256": sha, "registered": _now()}
    p = _write_manifest(rdir, RESOURCES[name], [entry], "registered")
    log(f"{name}: manifest {p}")
    return rdir


def manifest(name: str, root: Path) -> dict | None:
    p = root / name / MANIFEST
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def resource_file(name: str, root: Path, pattern: str) -> Path:
    """Path of a fetched (or registered) resource file matching ``pattern`` (a glob over the manifest's files)."""
    man = manifest(name, root)
    if man is None:
        raise FetchError(f"{name}: not fetched under {root} (run `asebind fetch {name}`)")
    for e in man["files"]:
        cands = [e.get("path")] if "path" in e else [*e.get("unpacked", []), e["file"]]
        for c in cands:
            p = Path(c) if Path(c).is_absolute() else root / name / c
            if p.match(pattern):
                return p
    raise FetchError(f"{name}: no file matching {pattern!r} in its manifest")
