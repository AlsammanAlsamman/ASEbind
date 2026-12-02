"""What ``asebind fetch`` can download. Each resource goes into ``<resources dir>/<name>/`` with a manifest.

Checksums: when the provider publishes one (UCSC md5sum.txt, Zenodo md5) it is checked; sha256 is always recorded.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class FileSpec:
    url: str
    md5: str | None = None
    unpack: str | None = None  # None | "gunzip" | "unzip" | "untar"


@dataclass(frozen=True)
class Resource:
    name: str
    description: str
    release: str
    licence: str
    files: tuple[FileSpec, ...]
    note: str = ""
    tags: tuple[str, ...] = field(default_factory=tuple)


_UCSC = "https://hgdownload.soe.ucsc.edu/goldenPath"
_H12 = "https://hocomoco12.autosome.org/final_bundle/hocomoco12/H12CORE"
_ZEN = "https://zenodo.org/api/records/14174114/files"
_GEO = "https://ftp.ncbi.nlm.nih.gov/geo/series"
_REL = "https://github.com/AlsammanAlsamman/ASEbind/releases/download/v0.1.0"
_GEUV = "https://ftp.ebi.ac.uk/biostudies/fire/E-GEUV-/001/E-GEUV-1/Files/E-GEUV-1"

RESOURCES: dict[str, Resource] = {
    r.name: r
    for r in [
        Resource(
            "asebind_model",
            "ASEbind trained binding model v2 (asebind+oth, 275 TFs, trained on ADASTRA Mabel v6.1)",
            "v0.1.0",
            "MIT (this repository); trained on ADASTRA, HOCOMOCO v12, JASPAR 2024 and CIS-BP data",
            (
                FileSpec(f"{_REL}/model.joblib", md5="aa7864b7cacb89108311ca6f99682ebb"),
                FileSpec(f"{_REL}/model.json", md5="1f53941ead59edbabdb7d96fa5c1cdc1"),
            ),
            note="joblib files run code when loaded: the md5 is checked before use",
            tags=("model",),
        ),
        Resource(
            "hocomoco_v12",
            "HOCOMOCO v12 CORE human PWMs (MEME format) and motif annotation",
            "v12 H12CORE",
            "CC-BY 4.0 (HOCOMOCO terms)",
            (
                FileSpec(f"{_H12}/formatted_motifs/H12CORE_meme_format.meme"),
                FileSpec(f"{_H12}/H12CORE_annotation.jsonl"),
            ),
            tags=("motifs",),
        ),
        Resource(
            "jaspar2024",
            "JASPAR 2024 CORE vertebrates non-redundant PFMs (MEME format)",
            "2024",
            "CC-BY 4.0",
            (
                FileSpec(
                    "https://jaspar.elixir.no/download/data/2024/CORE/JASPAR2024_CORE_vertebrates_non-redundant_pfms_meme.txt"
                ),
            ),
            tags=("motifs",),
        ),
        Resource(
            "hg19",
            "UCSC hg19 (GRCh37) genome FASTA, unpacked and indexed",
            "hg19",
            "public (UCSC)",
            (
                FileSpec(
                    f"{_UCSC}/hg19/bigZips/hg19.fa.gz",
                    md5="806c02398f5ac5da8ffd6da2d1d5d1a9",
                    unpack="gunzip",
                ),
            ),
            tags=("genome",),
        ),
        Resource(
            "hg38",
            "UCSC hg38 (GRCh38) genome FASTA, unpacked and indexed",
            "hg38",
            "public (UCSC)",
            (
                FileSpec(
                    f"{_UCSC}/hg38/bigZips/hg38.fa.gz",
                    md5="1c9dcaddfa41027f17cd8f7a82c7293b",
                    unpack="gunzip",
                ),
            ),
            tags=("genome",),
        ),
        Resource(
            "adastra_mabel_v6.1",
            "ADASTRA allele-specific TF binding, release Mabel v6.1 (hg38; every tested heterozygous SNV per TF)",
            "v6.1 Mabel (2024-11-16)",
            "CC-BY 4.0",
            (
                FileSpec(
                    f"{_ZEN}/ADASTRA.v.6.1.Mabel.zip/content",
                    md5="4a3672e8261c49c37d8d2297393b0069",
                    unpack="unzip",
                ),
                FileSpec(
                    f"{_ZEN}/readme.ADASTRA.Mabel.v6.1.txt/content", md5="45e7b826c1b4043bf2b28d10d2e1b134"
                ),
            ),
            note="Zenodo may refuse cluster IP ranges; fetch from a workstation into the shared resources dir.",
            tags=("labels",),
        ),
        Resource(
            "geuvadis",
            "Geuvadis LCL RNA-seq (Lappalainen 2013): ASE counts (GD462, coverage >= 8), EUR373 gene eQTLs, "
            "phased genotypes of the RNA-seq samples (1000 Genomes phase 1, GRCh37)",
            "E-GEUV-1 (BioStudies)",
            "public (EBI)",
            (
                FileSpec(
                    f"{_GEUV}/analysis_results/GD462.ASE.COV8.ANNOT_PTV.txt.gz",
                    md5="ec176464c087ce6038bbfc33c477b90d",
                ),
                FileSpec(
                    f"{_GEUV}/analysis_results/EUR373.gene.cis.FDR5.all.rs137.txt.gz",
                    md5="801d9b92d6c4dadb76fe3565076bfe86",
                ),
                FileSpec(
                    f"{_GEUV}/analysis_results/EUR373.gene.cis.FDR5.best.rs137.txt.gz",
                    md5="3b22c8f7311fe4678f9bbf44263ef0cc",
                ),
                FileSpec(
                    f"{_GEUV}/analysis_results/GeuvadisRNASeqAnalysisFiles_README.txt",
                    md5="97c7c5febe0d33dca9900ae58f18bea7",
                ),
                FileSpec(
                    f"{_GEUV}/genotypes/Phase1.Geuvadis_dbSnp137_idconvert.txt.gz",
                    md5="6ee5c01707f4092f7ac0d2fa5d82a1c5",
                ),
                FileSpec(
                    f"{_GEUV}/genotypes/GEUVADIS.chr1.PH1PH2_465.IMPFRQFILT_BIALLELIC_PH.annotv2.genotypes.vcf.gz",
                    md5="195b2159b626937c14f268b073d6399a",
                ),
                FileSpec(
                    f"{_GEUV}/genotypes/GEUVADIS.chr2.PH1PH2_465.IMPFRQFILT_BIALLELIC_PH.annotv2.genotypes.vcf.gz",
                    md5="75d8eecfdf2fa604c508afbc79c0c553",
                ),
                FileSpec(
                    f"{_GEUV}/genotypes/GEUVADIS.chr3.PH1PH2_465.IMPFRQFILT_BIALLELIC_PH.annotv2.genotypes.vcf.gz",
                    md5="4d46f6ec74cf424b34cfa8bd1eb9d4c5",
                ),
                FileSpec(
                    f"{_GEUV}/genotypes/GEUVADIS.chr4.PH1PH2_465.IMPFRQFILT_BIALLELIC_PH.annotv2.genotypes.vcf.gz",
                    md5="4aec8ad8b53dd6c32ac040859a5779e8",
                ),
                FileSpec(
                    f"{_GEUV}/genotypes/GEUVADIS.chr5.PH1PH2_465.IMPFRQFILT_BIALLELIC_PH.annotv2.genotypes.vcf.gz",
                    md5="f031246d68cf7f38be55685b43b4114c",
                ),
                FileSpec(
                    f"{_GEUV}/genotypes/GEUVADIS.chr6.PH1PH2_465.IMPFRQFILT_BIALLELIC_PH.annotv2.genotypes.vcf.gz",
                    md5="900aec0863f36214fcd77c8f9047257c",
                ),
                FileSpec(
                    f"{_GEUV}/genotypes/GEUVADIS.chr7.PH1PH2_465.IMPFRQFILT_BIALLELIC_PH.annotv2.genotypes.vcf.gz",
                    md5="b8312afa11594aa5a1e70663bcb86985",
                ),
                FileSpec(
                    f"{_GEUV}/genotypes/GEUVADIS.chr8.PH1PH2_465.IMPFRQFILT_BIALLELIC_PH.annotv2.genotypes.vcf.gz",
                    md5="53008d07ab8a2bbc27e3e2fe747870d9",
                ),
                FileSpec(
                    f"{_GEUV}/genotypes/GEUVADIS.chr9.PH1PH2_465.IMPFRQFILT_BIALLELIC_PH.annotv2.genotypes.vcf.gz",
                    md5="ed50819e920cde4bb365fdf66c5b749f",
                ),
                FileSpec(
                    f"{_GEUV}/genotypes/GEUVADIS.chr10.PH1PH2_465.IMPFRQFILT_BIALLELIC_PH.annotv2.genotypes.vcf.gz",
                    md5="5aaf58b19191e64d3360c9e3e8991b05",
                ),
                FileSpec(
                    f"{_GEUV}/genotypes/GEUVADIS.chr11.PH1PH2_465.IMPFRQFILT_BIALLELIC_PH.annotv2.genotypes.vcf.gz",
                    md5="275e7c14e79675ad628c6aaed576d7ca",
                ),
                FileSpec(
                    f"{_GEUV}/genotypes/GEUVADIS.chr12.PH1PH2_465.IMPFRQFILT_BIALLELIC_PH.annotv2.genotypes.vcf.gz",
                    md5="3f0882b54e287fab061c6ff89bb491e5",
                ),
                FileSpec(
                    f"{_GEUV}/genotypes/GEUVADIS.chr13.PH1PH2_465.IMPFRQFILT_BIALLELIC_PH.annotv2.genotypes.vcf.gz",
                    md5="1a01f756e2a35b891630a7f1d6960fda",
                ),
                FileSpec(
                    f"{_GEUV}/genotypes/GEUVADIS.chr14.PH1PH2_465.IMPFRQFILT_BIALLELIC_PH.annotv2.genotypes.vcf.gz",
                    md5="d37d0d471bbe36acaa38013e38da1a2a",
                ),
                FileSpec(
                    f"{_GEUV}/genotypes/GEUVADIS.chr15.PH1PH2_465.IMPFRQFILT_BIALLELIC_PH.annotv2.genotypes.vcf.gz",
                    md5="ef368400d3678824c94d874780bcec79",
                ),
                FileSpec(
                    f"{_GEUV}/genotypes/GEUVADIS.chr16.PH1PH2_465.IMPFRQFILT_BIALLELIC_PH.annotv2.genotypes.vcf.gz",
                    md5="fe251a7f82953a0b4d997a827819d81c",
                ),
                FileSpec(
                    f"{_GEUV}/genotypes/GEUVADIS.chr17.PH1PH2_465.IMPFRQFILT_BIALLELIC_PH.annotv2.genotypes.vcf.gz",
                    md5="a82477edffd73bedeb4e73700db5cfd4",
                ),
                FileSpec(
                    f"{_GEUV}/genotypes/GEUVADIS.chr18.PH1PH2_465.IMPFRQFILT_BIALLELIC_PH.annotv2.genotypes.vcf.gz",
                    md5="13346cf3e268743f0a7dea6bc8988591",
                ),
                FileSpec(
                    f"{_GEUV}/genotypes/GEUVADIS.chr19.PH1PH2_465.IMPFRQFILT_BIALLELIC_PH.annotv2.genotypes.vcf.gz",
                    md5="b4bcd1b92ec25f51b8772200f0190ee9",
                ),
                FileSpec(
                    f"{_GEUV}/genotypes/GEUVADIS.chr20.PH1PH2_465.IMPFRQFILT_BIALLELIC_PH.annotv2.genotypes.vcf.gz",
                    md5="83b32dfb10e6d1d072421964e201a778",
                ),
                FileSpec(
                    f"{_GEUV}/genotypes/GEUVADIS.chr21.PH1PH2_465.IMPFRQFILT_BIALLELIC_PH.annotv2.genotypes.vcf.gz",
                    md5="1ac8e4b74c4236f8ec5ff29b8151669b",
                ),
                FileSpec(
                    f"{_GEUV}/genotypes/GEUVADIS.chr22.PH1PH2_465.IMPFRQFILT_BIALLELIC_PH.annotv2.genotypes.vcf.gz",
                    md5="25ed20e8cb1d4dab14892a92a9965c03",
                ),
            ),
            note="Real-data tests of I-36 (haplotype score vs ASE) and I-37 (eQTL loci of the Tewhey MPRA).",
            tags=("validation",),
        ),
        Resource(
            "tewhey2016_mpra",
            "Tewhey et al. 2016 (Cell 165:1519) MPRA of Geuvadis LCL eQTL variants: GEO counts + supplementary tables",
            "GSE75661 (processed counts)",
            "public (GEO; journal supplementary data)",
            tuple(
                [
                    FileSpec(f"{_GEO}/GSE75nnn/GSE75661/suppl/GSE75661_{s}_collapsed_counts.txt.gz")
                    for s in ("79k", "7.5k")
                ]
            ),
            note="No published md5; the manifest records ours. The journal supplements are not open access "
            "(PMC serves a browser check), so emVars are called from the counts. Truth set for I-37 (I-23).",
            tags=("validation",),
        ),
        Resource(
            "ancestral_grch38",
            "Ensembl ancestral alleles for GRCh38 (EPO primate alignments; upper case = high confidence)",
            "Ensembl current_fasta (file dated 2022-03-19)",
            "public (Ensembl)",
            (
                FileSpec(
                    "https://ftp.ensembl.org/pub/current_fasta/ancestral_alleles/homo_sapiens_ancestor_GRCh38.tar.gz",
                    md5="d29338514407ac418643404d8e8471f5",
                    unpack="untar",
                ),
            ),
            tags=("evolution",),
        ),
        Resource(
            "phylop100_hg38",
            "UCSC phyloP 100-way vertebrate conservation, hg38 (bigWig)",
            "hg38 phyloP100way",
            "public (UCSC)",
            (
                FileSpec(
                    f"{_UCSC}/hg38/phyloP100way/hg38.phyloP100way.bw", md5="43858006bdf98145b6fd239490bd0478"
                ),
            ),
            tags=("evolution",),
        ),
        Resource(
            "zoonomia241_phylop_hg38",
            "Zoonomia 241-mammal Cactus phyloP, hg38 (bigWig, UCSC copy)",
            "hg38 cactus241way",
            "public (UCSC / Zoonomia)",
            (
                FileSpec(
                    f"{_UCSC}/hg38/cactus241way/cactus241way.phyloP.bw",
                    md5="fffa7057e9afa1e177090108775d6418",
                ),
            ),
            note="UCSC md5sum.txt names it hg38.cactus241way.phyloP.bw; same md5 (checked 2026-12-01).",
            tags=("evolution",),
        ),
        Resource(
            "cisbp_escores_3.10",
            "CIS-BP 3.10 PBM 8-mer E-scores (all species); register a local copy with `asebind fetch --register`",
            "3.10",
            "CIS-BP terms (academic use)",
            (),
            note="CIS-BP bulk downloads go through a web form; download by hand, then register the file.",
            tags=("escores",),
        ),
    ]
}
