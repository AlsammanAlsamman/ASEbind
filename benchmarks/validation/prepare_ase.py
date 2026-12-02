"""Real-data test of I-36, step 2: haplotype-level ASE and the haplotypes of each person x eQTL gene.

Unit = person:gene. Copy of interest = haplotype 1 of the phased Geuvadis genotypes.
* ASE (GD462 file, sites with >= 8 reads): at each heterozygous, phased exonic site of an eQTL gene, reads of the
  allele on haplotype 1 (k) out of all reads (n); the null share q is the file's REF_RATIO (reference-mapping bias)
  when haplotype 1 carries REF, else 1 - REF_RATIO. Per unit: k and n summed, log2 ratio corrected by the mean
  logit2(q) (read-weighted), binomial P against the read-weighted q (no overdispersion: use as a filter only).
* Haplotypes: the allele on haplotype 1 at each candidate variant of the gene where the person is heterozygous.
* Positive control: units heterozygous at the gene's lead eQTL variant; the copy carrying the allele that raises
  expression (sign of rvalue for the non-reference allele) should be the higher one.

Outputs in OUT: ase_units.tsv (unit, sample, gene, k, n, log2_ratio, p_value, sites), haplotypes.tsv
(unit, id, copy_allele), lead_control.tsv.
Usage: python -I prepare_ase.py GEUVADIS_DIR PREP_DIR OUT [--min-reads 20]
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

GENE_RE = re.compile(r"GENE_ID=([^;]*)")


def site_genes(info: pd.Series) -> pd.Series:
    """The single Ensembl gene of a site from EXON_INFO (sites in several genes -> NaN)."""

    def one(s: str) -> str | float:
        m = GENE_RE.search(s)
        if not m:
            return np.nan
        g = {x for x in m.group(1).split(",") if x.startswith("ENSG")}
        return g.pop() if len(g) == 1 else np.nan

    return info.map(one)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("geuvadis")
    ap.add_argument("prep")
    ap.add_argument("out")
    ap.add_argument("--min-reads", type=int, default=20)
    a = ap.parse_args()
    g, prep, out = Path(a.geuvadis), Path(a.prep), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cand = pd.read_csv(prep / "candidates.tsv", sep="\t")
    genes = set(cand["gene"])
    gt = pd.read_csv(prep / "genotypes.tsv.gz", sep="\t", dtype="category")  # GT strings: few categories
    gt.index = gt.pop("id").astype(str)
    samples = set(gt.columns)
    print(f"genotypes: {gt.shape[0]} sites x {gt.shape[1]} samples", flush=True)
    pos_id = pd.Series(gt.index, index=[":".join(i.split(":")[:2]) for i in gt.index])
    pos_id = pos_id[~pos_id.index.duplicated(keep=False)]

    parts = []
    cols = ["INDIVIDUAL", "CHR", "POS", "REF_COUNT", "NONREF_COUNT", "TOTAL_COUNT", "REF_RATIO", "EXON_INFO"]
    for ch in pd.read_csv(
        g / "GD462.ASE.COV8.ANNOT_PTV.txt.gz", sep="\t", usecols=cols, chunksize=1_000_000, dtype={"CHR": str}
    ):
        ch["gene"] = site_genes(ch["EXON_INFO"])
        ch = ch[ch["gene"].isin(genes)].drop(columns="EXON_INFO")
        ch["sample"] = ch["INDIVIDUAL"].str.split(".").str[0]
        ch = ch[ch["sample"].isin(samples)]
        ch["id"] = (ch["CHR"] + ":" + ch["POS"].astype(str)).map(pos_id)
        parts.append(ch.dropna(subset=["id"]))
    ase = pd.concat(parts, ignore_index=True)
    print(f"ASE rows at eQTL genes with genotypes: {len(ase)}", flush=True)

    # phase of each ASE site in each person
    gts = gt.loc[ase["id"].unique()]
    ase["gt"] = [gts.at[i, s] for i, s in zip(ase["id"], ase["sample"], strict=True)]
    ase = ase[ase["gt"].isin(["0|1", "1|0"])]
    hap1_ref = ase["gt"].str[0] == "0"
    ase["k"] = np.where(hap1_ref, ase["REF_COUNT"], ase["NONREF_COUNT"])
    ase["n"] = ase["REF_COUNT"] + ase["NONREF_COUNT"]
    ase["q"] = np.where(hap1_ref, ase["REF_RATIO"], 1 - ase["REF_RATIO"]).clip(0.05, 0.95)
    ase["unit"] = ase["sample"] + ":" + ase["gene"]
    ase["lq_n"] = np.log2(ase["q"] / (1 - ase["q"])) * ase["n"]
    ase["q_n"] = ase["q"] * ase["n"]
    u = ase.groupby(["unit", "sample", "gene"], as_index=False).agg(
        k=("k", "sum"), n=("n", "sum"), lq_n=("lq_n", "sum"), q_n=("q_n", "sum"), sites=("id", "nunique")
    )
    u = u[u["n"] >= a.min_reads].copy()
    u["log2_ratio"] = np.log2((u["k"] + 0.5) / (u["n"] - u["k"] + 0.5)) - u["lq_n"] / u["n"]
    qbar = u["q_n"] / u["n"]
    u["p_value"] = [
        stats.binomtest(int(k), int(n), q).pvalue for k, n, q in zip(u["k"], u["n"], qbar, strict=True)
    ]
    u.drop(columns=["lq_n", "q_n"]).to_csv(out / "ase_units.tsv", sep="\t", index=False, float_format="%.6g")
    print(f"ASE units: {len(u)} ({u['gene'].nunique()} genes, {u['sample'].nunique()} people)", flush=True)

    # haplotype 1 alleles at heterozygous candidate variants
    hap = []
    cg = cand[cand["id"].isin(gt.index)]
    for gene, d in cg.groupby("gene"):
        people = u.loc[u["gene"] == gene, "sample"]
        if people.empty:
            continue
        sub = gt.loc[d["id"], people.tolist()]
        for vid, row in sub.iterrows():
            ref, alt = vid.split(":")[2:4]
            for s, x in row.items():
                if x in ("0|1", "1|0"):
                    hap.append((f"{s}:{gene}", vid, ref if x[0] == "0" else alt))
    hap = pd.DataFrame(hap, columns=["unit", "id", "copy_allele"])
    hap.to_csv(out / "haplotypes.tsv", sep="\t", index=False)
    print(
        f"haplotype rows {len(hap)}; units with >= 1 heterozygous candidate {hap['unit'].nunique()}",
        flush=True,
    )

    # positive control: the lead eQTL's expression-raising allele
    lead = cand[cand["rank"] == 1].set_index("gene")
    rows = []
    for _, r in u.iterrows():
        if r["gene"] not in lead.index or lead.at[r["gene"], "id"] not in gt.index:
            continue
        x = gt.at[lead.at[r["gene"], "id"], r["sample"]]
        if x not in ("0|1", "1|0"):
            continue
        hap1_alt = x[0] == "1"
        up = np.sign(lead.at[r["gene"], "rvalue"]) * (1 if hap1_alt else -1)
        rows.append(
            {"unit": r["unit"], "predicted": up, "log2_ratio": r["log2_ratio"], "p_value": r["p_value"]}
        )
    lc = pd.DataFrame(rows)
    lc.to_csv(out / "lead_control.tsv", sep="\t", index=False, float_format="%.6g")
    sig = lc[lc["p_value"] < 1e-3]
    agree = (np.sign(sig["log2_ratio"]) == sig["predicted"]).mean() if len(sig) else np.nan
    print(
        f"positive control: {len(lc)} units het at the lead; {len(sig)} with ASE P < 1e-3; "
        f"direction agrees {agree:.3f}"
    )
    print("ASEPREPDONE")


if __name__ == "__main__":
    main()
