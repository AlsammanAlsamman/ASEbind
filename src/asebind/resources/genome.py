"""Indexed FASTA access (samtools-compatible ``.fai``), written in Python so no external tool is needed."""

from __future__ import annotations

from pathlib import Path


def build_fai(fasta: Path, force: bool = False) -> Path:
    """Write ``<fasta>.fai`` (name, length, offset, bases per line, bytes per line) unless it exists."""
    fasta = Path(fasta)
    fai = fasta.with_name(fasta.name + ".fai")
    if fai.exists() and not force:
        return fai
    rows: list[tuple[str, int, int, int, int]] = []
    name, length, offset, lb, lw = None, 0, 0, 0, 0
    pos = 0
    last_short = False
    with open(fasta, "rb") as fh:
        for line in fh:
            n = len(line)
            if line.startswith(b">"):
                if name is not None:
                    rows.append((name, length, offset, lb, lw))
                name = line[1:].split()[0].decode()
                length, offset, lb, lw, last_short = 0, pos + n, 0, 0, False
            else:
                bases = len(line.rstrip(b"\r\n"))
                if lb == 0:
                    lb, lw = bases, n
                elif last_short and bases:
                    raise ValueError(f"{fasta}: uneven line lengths in {name}")
                last_short = bases < lb
                length += bases
            pos += n
    if name is not None:
        rows.append((name, length, offset, lb, lw))
    tmp = fai.with_name(fai.name + ".part")
    tmp.write_text("".join(f"{r[0]}\t{r[1]}\t{r[2]}\t{r[3]}\t{r[4]}\n" for r in rows))
    tmp.replace(fai)
    return fai


class Fasta:
    """Random access to an indexed FASTA. Coordinates are 0-based half-open; sequence returned upper-case."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.index: dict[str, tuple[int, int, int, int]] = {}
        for line in build_fai(self.path).read_text().splitlines():
            name, length, offset, lb, lw = line.split("\t")
            self.index[name] = (int(length), int(offset), int(lb), int(lw))
        self._fh = open(self.path, "rb")

    def close(self) -> None:
        self._fh.close()

    def __enter__(self) -> Fasta:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def chrom_name(self, chrom: str) -> str:
        """Accept ``1``/``chr1``/``MT``/``chrM`` whatever the FASTA uses."""
        c = str(chrom)
        if c in self.index:
            return c
        alt = c[3:] if c.startswith("chr") else "chr" + c
        if alt in self.index:
            return alt
        for a, b in (("chrM", "MT"), ("MT", "chrM"), ("M", "chrM"), ("chrMT", "chrM")):
            if c == a and b in self.index:
                return b
        raise KeyError(f"chromosome {chrom!r} not in {self.path.name}")

    def length(self, chrom: str) -> int:
        return self.index[self.chrom_name(chrom)][0]

    def fetch(self, chrom: str, start: int, end: int, upper: bool = True) -> str:
        length, offset, lb, lw = self.index[self.chrom_name(chrom)]
        start, end = max(0, start), min(end, length)
        if end <= start:
            return ""
        first = offset + (start // lb) * lw + start % lb
        last = offset + ((end - 1) // lb) * lw + (end - 1) % lb
        self._fh.seek(first)
        raw = self._fh.read(last - first + 1)
        s = raw.replace(b"\n", b"").replace(b"\r", b"").decode()
        return s.upper() if upper else s

    def base(self, chrom: str, pos1: int) -> str:
        """Reference base at a 1-based position."""
        return self.fetch(chrom, pos1 - 1, pos1)
