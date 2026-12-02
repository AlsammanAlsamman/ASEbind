"""Write README.md. Every number is read from a result file in this repository.

Sources: benchmarks/model_v2_oth/training_info.json (model), benchmarks/phase3_features/feature_comparison.tsv
(held-out accuracy), benchmarks/validation_v1/ (genome-wide tests), examples/quickstart/ (example output).
Usage: python benchmarks/make_readme.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/AlsammanAlsamman/ASEbind"
MODEL = "asebind+oth"  # the released model (v2)
SPLITS = {"by_snp": "unseen SNPs", "by_chrom": "unseen chromosomes", "by_tf": "unseen TFs"}


def tsv(p: str) -> pd.DataFrame:
    return pd.read_csv(ROOT / p, sep="\t")


def example_rows() -> list[str]:
    v = tsv("examples/quickstart/variants_hg19.tsv")
    p = tsv("examples/quickstart/expected/asebind_predictions.tsv")
    rows = []
    for _, r in v.iterrows():
        gene, known = r["note"].split(":", 1)
        c = p[(p["id"] == r["id"]) & (p["call"] != "none")].sort_values("p_none").head(3)
        calls = ", ".join(
            f"{t} {'gained' if k == 'gained' else 'lost'} ({max(g, lo):.2f})"
            for t, k, g, lo in zip(c["tf"], c["call"], c["p_gained"], c["p_lost"], strict=True)
        )
        rows.append(f"| `{r['id']}` | {gene.split(' (')[0]} | {known.strip()} | {calls or 'no call'} |")
    return rows


def main() -> None:
    info = json.loads((ROOT / "benchmarks/model_v2_oth/training_info.json").read_text(encoding="utf-8"))
    n_tf, n_rows = len(info["tfs"]), info["trained_rows"]
    cc = info["class_counts"]
    fc = tsv("benchmarks/phase3_features/feature_comparison.tsv")
    m = fc[fc["model"] == MODEL].set_index("split")
    hgb = fc[fc["model"] == "hgb"].set_index("split")
    esc = tsv("examples/quickstart/expected_with_escores/asebind_predictions.tsv")
    n_pbm = esc.loc[esc["tier"] == "pbm+pwm", "tf"].nunique()
    ctl = tsv("benchmarks/validation_v1/i36_controls.tsv").set_index(["score", "set"])
    lead = ctl.loc[("score", "lead eQTL homozygous")]
    pos = tsv("benchmarks/validation_v1/i36_summary.tsv")
    pos = pos[pos["set"].str.startswith("positive control")].iloc[0]
    i37 = tsv("benchmarks/validation_v1/i37_summary.tsv")
    diff = i37[i37["metric"].str.startswith("auprc: ASEbind - flat")].iloc[0]
    ci = diff["metric"].split("(95% CI ")[1].rstrip(")")
    mpra = i37[i37["metric"] == "AUC of ASEbind score"].iloc[0]

    acc = [
        f"| {SPLITS[s]} | {m.at[s, 'gain_vs_loss_auc_mean']:.2f} | {m.at[s, 'macro_auc_mean']:.2f} | "
        f"{m.at[s, 'ece_mean']:.3f} | {hgb.at[s, 'ece_mean']:.3f} |"
        for s in SPLITS
    ]
    text = f"""<p align="center">
  <img src="docs/assets/asebind_logo.png" alt="ASEbind" width="260">
</p>

<p align="center">
  <b>Does this variant change transcription-factor binding?</b><br>
  Calibrated probabilities of gain, loss or no change for every SNP &times; TF,
  learned from allele-specific binding measured in ChIP-seq.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-%E2%89%A53.10-2a78d6" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/licence-MIT-d9d8d3" alt="MIT licence">
  <img src="https://img.shields.io/badge/version-0.1.0-2a78d6" alt="version 0.1.0">
  <img src="https://img.shields.io/badge/TFs-{n_tf}-e34948" alt="{n_tf} TFs">
</p>

---

## Why ASEbind

- **Learned from measurements, not motif scores alone.** {n_rows:,} SNP &times; TF observations from
  [ADASTRA](https://adastra.autosome.org) allele-specific ChIP-seq: {cc["gained"]:,} gains, {cc["lost"]:,} losses and
  {cc["none"]:,} measured *no-change* sites.
- **{n_tf} TFs**, {n_pbm} of them with protein-binding-microarray evidence as well as a motif.
- **Probabilities you can trust as probabilities.** Calibration error {m.at["by_snp", "ece_mean"]:.3f}, against
  {hgb.at["by_snp", "ece_mean"]:.3f} for plain gradient boosting.
- **Consistent by construction.** Swapping the two alleles swaps gain and loss exactly.
- **Careful with input.** Genome build check, swapped and minus-strand alleles fixed and flagged, A/T and C/G SNPs
  flagged.

## How it works

```mermaid
flowchart LR
  A[VCF / TSV variants] --> B[allele and build check<br>against the genome]
  B --> C[51-bp window<br>for both alleles]
  C --> D[motif scan<br>HOCOMOCO v12 + JASPAR 2024]
  C --> E[PBM 8-mer E-scores<br>CIS-BP, optional]
  C --> F[other TFs' motifs<br>in the window]
  D & E & F --> G[antisymmetric<br>gradient boosting]
  G --> H[isotonic calibration]
  H --> I[P gain / loss / none<br>TSV + xlsx]
```

## Quick start

```bash
git clone {REPO}.git && cd ASEbind
pip install -e .
asebind fetch asebind_model hocomoco_v12 jaspar2024 hg19     # model, motifs and genome (~1 GB, once)
asebind --config examples/quickstart/asebind.yaml predict    # -> results/quickstart/
```

Five well-studied regulatory SNPs, scored with no tuning (`examples/quickstart/expected/`; top calls, P in brackets):

| SNP | Gene | What is known | ASEbind |
|---|---|---|---|
{chr(10).join(example_rows())}

A step-by-step guide with the output explained is in **[docs/ASEbind_tutorial.pdf](docs/ASEbind_tutorial.pdf)**.

## How accurate is it

Held out from training (5 folds; `benchmarks/PHASE3_REPORT.md`):

| Held out | Gain vs loss AUC | Macro AUC (3 classes) | Calibration error | Calibration error, plain boosting |
|---|---|---|---|---|
{chr(10).join(acc)}

Telling gain from loss from sequence alone is hard, and the AUCs are modest. Use the probabilities, not only the
calls.

## What it does not do

Tested genome-wide and reported as found (`benchmarks/validation_v1/`):

- **Predict which copy of a gene is more expressed.** Summed over the variants on each copy, binding changes did
  not explain Geuvadis allele-specific expression beyond the eQTL itself. Where the lead eQTL could not explain it,
  direction agreement was {lead["agree"]:.0%} (95% CI {lead["ci_low"]:.0%}-{lead["ci_high"]:.0%}). The positive
  control, the lead eQTL allele, agreed {pos["direction_agree"]:.0%}.
- **Improve fine-mapping as a prior.** No gain in ranking MPRA-validated variants on held-out chromosomes (AUPRC
  difference {diff["value"]:+.3f}, 95% CI {ci}). On its own, the score separates MPRA emVars from other active
  variants with AUC {mpra["value"]:.2f}.

## More

| | |
|---|---|
| [Tutorial (PDF)](docs/ASEbind_tutorial.pdf) | install, predict, read the output, ASE test |
| [docs/CONFIG.md](docs/CONFIG.md) | configuration: YAML, command line, environment, HPC modules |
| [benchmarks/PHASE3_REPORT.md](benchmarks/PHASE3_REPORT.md) | the model on ADASTRA, every split |
| [benchmarks/REPORT.md](benchmarks/REPORT.md) | re-test of SNPeBoT-style models on SNPeBoT's own data |
| [scripts/hpc/](scripts/hpc/README.md) | retrain or re-run the validations on a SLURM cluster |

ASEbind is written from scratch. It started from a re-test of
[SNPeBoT](https://github.com/structuralbioinformatics/SNPeBoT), but contains none of its code, model or data.

**Licence:** MIT. The model was trained on ADASTRA, HOCOMOCO v12, JASPAR 2024 and CIS-BP data; please cite those
resources too.

<sub>This README is generated by `benchmarks/make_readme.py`: every number above is read from a result file.</sub>
"""
    (ROOT / "README.md").write_text(text, encoding="utf-8")
    print("wrote README.md")


if __name__ == "__main__":
    main()
