"""Simulators with known truth (Phase 4): genomes with planted motifs, variants that create / destroy / miss a
site, VCF records with swapped alleles and strand flips, and an ADASTRA-like TF table."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

COMP = str.maketrans("ACGT", "TGCA")

# two toy TFs with distinct, strong motifs
MOTIFS = {"TFA": "TGATTCAC", "TFB": "GGGAAATTGC"}  # not palindromic, so the strand is defined


def revcomp(s: str) -> str:
    return s.translate(COMP)[::-1]


def meme_file(path: Path, motifs: dict[str, str] = MOTIFS, purity: float = 0.91) -> Path:
    other = (1 - purity) / 3
    lines = [
        "MEME version 4",
        "",
        "ALPHABET= ACGT",
        "",
        "strands: + -",
        "",
        "Background letter frequencies",
        "A 0.25 C 0.25 G 0.25 T 0.25",
        "",
    ]
    for i, (tf, cons) in enumerate(motifs.items()):
        lines += [
            f"MOTIF MA{i:04d}.1 {tf}",
            "",
            f"letter-probability matrix: alength= 4 w= {len(cons)} nsites= 20 E= 0",
        ]
        for b in cons:
            lines.append("  ".join(f"{purity if x == b else other:.4f}" for x in "ACGT"))
        lines.append("")
    path.write_text("\n".join(lines) + "\n")
    return path


def random_seq(rng: np.random.Generator, n: int) -> str:
    return "".join(rng.choice(list("ACGT"), n))


def genome_with_sites(path: Path, n_sites: int = 600, seed: int = 0, line: int = 60):
    """One chromosome; each site is a 61-bp block with a planted motif (either strand, varying offset) and a
    SNP whose alt allele either destroys the site (``lost``), or whose ref is a broken site that alt repairs
    (``gained``), or that lies in a block without a site (``none``). Returns (fasta path, truth table)."""
    rng = np.random.default_rng(seed)
    chunks, truth = [], []
    pos = 0
    tfs = list(MOTIFS)
    for i in range(n_sites):
        tf = tfs[i % len(tfs)]
        cons = MOTIFS[tf]
        block = list(random_seq(rng, 61))
        label = rng.choice(["gained", "lost", "none"])
        site = cons if rng.random() < 0.5 else revcomp(cons)
        snp_in_site = int(rng.integers(1, len(site) - 1))
        start = 30 - snp_in_site
        if label != "none":
            block[start : start + len(site)] = list(site)
        good = block[30]
        bad = rng.choice([b for b in "ACGT" if b != good])
        if label == "gained":
            ref, alt = bad, good
        elif label == "lost":
            ref, alt = good, bad
        else:
            ref, alt = good, bad
        block[30] = ref
        chunks.append("".join(block))
        truth.append(
            {
                "chrom": "chrS",
                "pos": pos + 31,
                "ref": ref,
                "alt": alt,
                "tf": tf,
                "label": label,
                "snp": f"chrS:{pos + 31}:{ref}:{alt}",
            }
        )
        pos += 61
    seq = "N" * 0 + "".join(chunks)
    with open(path, "w") as fh:
        fh.write(">chrS test\n")
        for k in range(0, len(seq), line):
            fh.write(seq[k : k + line] + "\n")
    return path, pd.DataFrame(truth)


def adastra_tf_file(path: Path, n: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        kind = rng.choice(["alt", "ref", "bal", "weak"])
        fr = {"alt": 0.6, "ref": 0.01, "bal": 0.8, "weak": 0.2}[kind]
        fa = {"alt": 0.01, "ref": 0.6, "bal": 0.9, "weak": 0.3}[kind]
        rows.append(
            {
                "#chr": "chr1",
                "start": 1000 + i,
                "end": 1001 + i,
                "ID": f"rs{i}",
                "ref": "A",
                "alt": "G",
                "repeat_type": "",
                "mean_BAD": 1.0,
                "mean_SNP_per_segment": 100.0,
                "n_aggregated": 2,
                "total_cover": 60 if kind != "weak" else 20,
                "es_mean_ref": 0.5 if kind == "ref" else -0.2,
                "es_mean_alt": 0.5 if kind == "alt" else -0.2,
                "fdrp_bh_ref": fr,
                "fdrp_bh_alt": fa,
                "motif_log_pref": 3.0,
                "motif_log_palt": 2.0,
                "motif_fc": -3.0,
                "motif_pos": 1,
                "motif_orient": "+",
                "motif_conc": "",
                "motif_index": 0,
                "_kind": kind,
            }
        )
    df = pd.DataFrame(rows)
    df.drop(columns="_kind").to_csv(path, sep="\t", index=False)
    return df


def ase_counts(
    rng: np.random.Generator,
    n_case: int = 40,
    n_ctrl: int = 30,
    p: float = 0.5,
    rho: float = 0.03,
    snvs: int = 3,
    depth: float = 30.0,
    ref_share: float = 0.5,
) -> pd.DataFrame:
    """Long per-person x SNV table. Each person's true copy fraction is Beta(p, rho) (overdispersion); each SNV
    adds reference bias: reads on the REF allele are favoured with share ``ref_share`` at no imbalance. Whether the
    copy of interest carries REF is random per SNV (``q`` = expected share of the copy of interest under no
    imbalance)."""
    rows = []
    s = (1 - rho) / rho
    for role, n, mean in (("case", n_case, p), ("control", n_ctrl, 0.5)):
        for i in range(n):
            frac = rng.beta(mean * s, (1 - mean) * s)
            for j in range(snvs):
                copy_is_ref = rng.random() < 0.5
                q = ref_share if copy_is_ref else 1 - ref_share
                lo = np.log(frac / (1 - frac)) + np.log(q / (1 - q))
                f = 1 / (1 + np.exp(-lo))
                tot = int(rng.poisson(depth))
                rows.append(
                    {
                        "sample": f"{role}{i}",
                        "population": "POP" + str(i % 2),
                        "role": role,
                        "snv": f"s{j}",
                        "k": int(rng.binomial(tot, f)),
                        "n": tot,
                        "q": q,
                    }
                )
    return pd.DataFrame(rows)


def haplotype_units(
    rng: np.random.Generator, n_units: int = 200, variants: int = 6, tfs: int = 5, noise: float = 0.3
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Units (genes) whose copy of interest carries ``variants`` variants, each scored for ``tfs`` TFs.

    Truth: the copy's ASE log2 ratio = sum of role x (P(gain) - P(loss)) of the copy's allele + normal noise.
    Half of the TFs are repressors. Returns predictions, haplotypes, ase, tf_roles."""
    tf_names = [f"TF{i}" for i in range(tfs)]
    roles = pd.DataFrame(
        {"tf": tf_names, "role": ["repressor" if i % 2 else "activator" for i in range(tfs)]}
    )
    sign = dict(zip(roles["tf"], np.where(roles["role"] == "activator", 1.0, -1.0), strict=True))
    pred, hap, ase = [], [], []
    for u in range(n_units):
        truth = 0.0
        for v in range(variants):
            vid = f"u{u}v{v}"
            base, eff = rng.choice(list("ACGT"), 2, replace=False)
            copy = eff if rng.random() < 0.5 else base
            hap.append({"unit": f"g{u}", "id": vid, "copy_allele": copy})
            for t in tf_names:
                pr = rng.dirichlet([0.4, 0.4, 2.0])  # most sites: mostly none
                pred.append(
                    {
                        "id": vid,
                        "tf": t,
                        "base_allele": base,
                        "effect_allele": eff,
                        "p_gained": pr[0],
                        "p_lost": pr[1],
                        "p_none": pr[2],
                    }
                )
                d = (pr[0] - pr[1]) * (1 if copy == eff else -1)
                truth += sign[t] * d
        ase.append({"unit": f"g{u}", "log2_ratio": truth + rng.normal(0, noise), "p_value": 0.001})
    return pd.DataFrame(pred), pd.DataFrame(hap), pd.DataFrame(ase), roles
