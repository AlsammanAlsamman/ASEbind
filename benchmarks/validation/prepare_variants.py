"""Real-data tests of I-36 and I-37, step 1: variants to score and their genotypes (GRCh37).

* eQTL genes: Geuvadis EUR373 best gene eQTLs (FDR 5%). Candidate regulatory variants per gene: SNVs in the
  EUR373 "all" file within ``--within`` orders of magnitude of the gene's best P value, at most ``--max-per-gene``
  (strongest first).
* MPRA variants: rsIDs of the Tewhey 2016 79k library (A/B oligo pairs), placed with the EUR373 "all" file.
* Genotypes of the Geuvadis RNA-seq samples at these variants and at every ASE site (GD462 ASE file), read with
  bcftools from the phased Geuvadis VCFs.

Outputs in OUT: variants.tsv (id chrom pos ref alt: input of asebind predict), candidates.tsv (gene, id, rank,
log10p, rvalue), mpra_variants.tsv (rsid, id, gene, rvalue, pvalue), genotypes.tsv.gz (id + one GT column per sample).
Usage: python -I prepare_variants.py GEUVADIS_DIR TEWHEY_DIR OUT [--within 1] [--max-per-gene 10]
"""

from __future__ import annotations

import argparse
import gzip
import os
import subprocess
from pathlib import Path

import pandas as pd

BCF = os.environ.get("BCFTOOLS", "bcftools")


def eqtls(gdir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    cols = ["SNP_ID", "GENE_ID", "CHR_SNP", "SNPpos", "rvalue", "pvalue", "log10pvalue"]
    best = pd.read_csv(
        gdir / "EUR373.gene.cis.FDR5.best.rs137.txt.gz",
        sep="\t",
        header=None,
        names=[
            "SNP_ID",
            "ID",
            "GENE_ID",
            "PROBE_ID",
            "CHR_SNP",
            "CHR_GENE",
            "SNPpos",
            "TSSpos",
            "distance",
            "rvalue",
            "pvalue",
            "log10pvalue",
        ],
    )[cols]
    allf = pd.read_csv(gdir / "EUR373.gene.cis.FDR5.all.rs137.txt.gz", sep="\t", usecols=cols)
    for d in (best, allf):
        d["gene"] = d["GENE_ID"].str.replace(r"\.\d+$", "", regex=True)
        d["chrom"] = d["CHR_SNP"].astype(str)
    return best, allf


def mpra_rsids(tdir: Path) -> set[str]:
    names = pd.read_csv(tdir / "GSE75661_79k_collapsed_counts.txt.gz", sep="\t", usecols=["Oligo"])["Oligo"]
    parts = names.str.split("_")
    ok = parts.str[0].str.startswith("rs") & parts.str[-1].isin(["A", "B"])
    return set(parts[ok].str[0])


def genotypes(gdir: Path, sites: pd.DataFrame, out: Path) -> pd.DataFrame:
    """bcftools query of the phased VCFs at the (chrom, pos) in ``sites``; returns id/chrom/pos/ref/alt/rsid."""
    rows = []
    gz = gzip.open(out / "genotypes.tsv.gz", "wt")  # noqa: SIM115 (written across the loop, closed below)
    header_done = False
    for chrom, s in sites.groupby("chrom"):
        vcf = gdir / f"GEUVADIS.chr{chrom}.PH1PH2_465.IMPFRQFILT_BIALLELIC_PH.annotv2.genotypes.vcf.gz"
        if not vcf.exists():
            continue
        reg = out / f"_regions_{chrom}.tsv"
        s[["chrom", "pos"]].drop_duplicates().sort_values("pos").to_csv(
            reg, sep="\t", header=False, index=False
        )
        opt = "-R" if Path(str(vcf) + ".tbi").exists() else "-T"
        if not header_done:
            samples = subprocess.run(
                [BCF, "query", "-l", str(vcf)], check=True, capture_output=True, text=True
            ).stdout.split()
            gz.write("\t".join(["id", *samples]) + "\n")
            header_done = True
        cmd = [BCF, "query", opt, str(reg), "-f", "%CHROM\t%POS\t%ID\t%REF\t%ALT[\t%GT]\n", str(vcf)]
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as p:
            for line in p.stdout:
                f = line.rstrip("\n").split("\t")
                vid = f"{f[0]}:{f[1]}:{f[3]}:{f[4]}"
                rows.append((vid, f[0], int(f[1]), f[3], f[4], f[2]))
                gz.write("\t".join([vid, *f[5:]]) + "\n")
        reg.unlink()
        print(f"chr{chrom}: {len(rows)} sites so far", flush=True)
    gz.close()
    return pd.DataFrame(rows, columns=["id", "chrom", "pos", "ref", "alt", "vcf_id"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("geuvadis")
    ap.add_argument("tewhey")
    ap.add_argument("out")
    ap.add_argument(
        "--within", type=float, default=1.0, help="orders of magnitude of P below the gene's best"
    )
    ap.add_argument("--max-per-gene", type=int, default=10)
    a = ap.parse_args()
    g, t, out = Path(a.geuvadis), Path(a.tewhey), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    best, allf = eqtls(g)
    lead = best.set_index("gene")["log10pvalue"]
    c = allf[allf["gene"].isin(lead.index)].copy()
    c = c[c["log10pvalue"] >= c["gene"].map(lead) - a.within]
    c = c.sort_values(["gene", "log10pvalue"], ascending=[True, False])
    c["rank"] = c.groupby("gene").cumcount() + 1
    c = c[c["rank"] <= a.max_per_gene]

    rs = mpra_rsids(t)
    m = allf[allf["SNP_ID"].isin(rs)].sort_values("log10pvalue", ascending=False).drop_duplicates("SNP_ID")
    print(
        f"MPRA rsIDs {len(rs)}; with a Geuvadis eQTL {len(m)}; genes {best['gene'].nunique()}; "
        f"candidates {len(c)}",
        flush=True,
    )

    ase_sites = set()
    with gzip.open(g / "GD462.ASE.COV8.ANNOT_PTV.txt.gz", "rt") as fh:
        next(fh)
        for line in fh:
            f = line.split("\t", 4)
            ase_sites.add((f[2], int(f[3])))
    ase = pd.DataFrame(sorted(ase_sites), columns=["chrom", "pos"])
    sites = pd.concat(
        [
            c[["chrom", "SNPpos"]].rename(columns={"SNPpos": "pos"}),
            m[["chrom", "SNPpos"]].rename(columns={"SNPpos": "pos"}),
            ase,
        ]
    )
    print(f"sites to genotype: {len(sites.drop_duplicates())} (ASE sites {len(ase)})", flush=True)
    v = genotypes(g, sites, out)
    v = v[v["ref"].str.fullmatch("[ACGT]") & v["alt"].str.fullmatch("[ACGT]")]
    key = v.set_index(["chrom", "pos"])["id"]
    key = key[~key.index.duplicated(keep=False)]  # drop positions with two variants

    def place(d: pd.DataFrame) -> pd.Series:
        return pd.Series(list(zip(d["chrom"], d["SNPpos"], strict=True)), index=d.index).map(key)

    c["id"] = place(c)
    m["id"] = place(m)
    c = c.dropna(subset=["id"])
    m = m.dropna(subset=["id"])
    c[["gene", "id", "rank", "log10pvalue", "rvalue", "SNP_ID"]].to_csv(
        out / "candidates.tsv", sep="\t", index=False
    )
    m.rename(columns={"SNP_ID": "rsid"})[["rsid", "id", "gene", "chrom", "rvalue", "pvalue"]].to_csv(
        out / "mpra_variants.tsv", sep="\t", index=False
    )
    score = v[v["id"].isin(set(c["id"]) | set(m["id"]))].drop_duplicates("id")
    score[["id", "chrom", "pos", "ref", "alt"]].to_csv(out / "variants.tsv", sep="\t", index=False)
    print(f"variants to score {len(score)}; candidates placed {len(c)}; MPRA placed {len(m)}")
    print("PREPDONE")


if __name__ == "__main__":
    main()
