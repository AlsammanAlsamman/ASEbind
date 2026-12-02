<p align="center">
  <img src="https://raw.githubusercontent.com/AlsammanAlsamman/ASEbind/main/docs/assets/asebind_logo_rounded.png" alt="ASEbind" width="280">
</p>

<p align="center">
  <b>Does this variant change transcription-factor binding?</b><br>
  Calibrated probabilities of gain, loss or no change for every SNP &times; TF,
  learned from allele-specific binding measured in ChIP-seq.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-%E2%89%A53.10-2a78d6" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/licence-MIT-d9d8d3" alt="MIT licence">
  <a href="https://pypi.org/project/asebind/">
    <img src="https://img.shields.io/pypi/v/asebind?color=2a78d6" alt="PyPI"></a>
  <img src="https://img.shields.io/badge/TFs-275-e34948" alt="275 TFs">
</p>

---

## Why ASEbind

- **Learned from measurements, not motif scores alone.** 612,864 SNP &times; TF observations from
  [ADASTRA](https://adastra.autosome.org) allele-specific ChIP-seq: 75,584 gains, 124,798 losses and
  412,482 measured *no-change* sites.
- **275 TFs**, 65 of them with protein-binding-microarray evidence as well as a motif.
- **Probabilities you can trust as probabilities.** Calibration error 0.028, against
  0.217 for plain gradient boosting.
- **Consistent by construction.** Swapping the two alleles swaps gain and loss exactly.
- **Careful with input.** Genome build check, swapped and minus-strand alleles fixed and flagged, A/T and C/G SNPs
  flagged.

## How it works

<p align="center">
  <img src="https://raw.githubusercontent.com/AlsammanAlsamman/ASEbind/main/docs/assets/how_it_works.svg" alt="How ASEbind works" width="100%">
</p>

Steps 1-6 run on your variants. The model in step 5 was trained once on measured allele-specific
binding and tested on SNPs, chromosomes and TFs it had not seen.

## Quick start

```bash
pip install asebind
asebind fetch asebind_model hocomoco_v12 jaspar2024 hg19     # model, motifs and genome (~1 GB, once)
asebind predict my_variants.vcf --out results                # P(gain/loss/none) per variant x TF

# the worked example below needs the repository's example files
git clone https://github.com/AlsammanAlsamman/ASEbind.git && cd ASEbind
asebind --config examples/quickstart/asebind.yaml predict    # -> results/quickstart/
```

Five well-studied regulatory SNPs, scored with no tuning (`examples/quickstart/expected/`; top calls, P in brackets):

| SNP | Gene | What is known | ASEbind |
|---|---|---|---|
| `rs12740374` | SORT1 | the T allele creates a C/EBP site (Musunuru et al. 2010) | CEBPA gained (0.69), CEBPB gained (0.68), CEBPG gained (0.57) |
| `rs6983267` | MYC 8q24 | the G allele binds TCF7L2 more strongly (Pomerantz et al. 2009) | LEF1 gained (0.65), TCF7 gained (0.62), PRDM1 lost (0.56) |
| `rs1421085` | FTO | the C allele disrupts an ARID5B motif (Claussnitzer et al. 2015) | ONECUT2 lost (0.66) |
| `rs4784227` | TOX3 | the T allele increases FOXA1 binding (Cowper-Sal-lari et al. 2012) | MAFG gained (0.51) |
| `rs10993994` | MSMB | the T allele lowers promoter activity and CREB binding (Lou et al. 2009) | CREB1 lost (0.76), ATF1 lost (0.63), CREM lost (0.53) |

A step-by-step guide with the output explained is in **[docs/ASEbind_tutorial.pdf](https://github.com/AlsammanAlsamman/ASEbind/blob/main/docs/ASEbind_tutorial.pdf)**.

## How accurate is it

Held out from training (5 folds; `benchmarks/PHASE3_REPORT.md`):

| Held out | Gain vs loss AUC | Macro AUC (3 classes) | Calibration error | Calibration error, plain boosting |
|---|---|---|---|---|
| unseen SNPs | 0.63 | 0.59 | 0.028 | 0.217 |
| unseen chromosomes | 0.63 | 0.59 | 0.029 | 0.218 |
| unseen TFs | 0.63 | 0.58 | 0.030 | 0.213 |

Telling gain from loss from sequence alone is hard, and the AUCs are modest. Use the probabilities, not only the
calls.

## What it does not do

Tested genome-wide and reported as found (`benchmarks/validation_v1/`):

- **Predict which copy of a gene is more expressed.** Summed over the variants on each copy, binding changes did
  not explain Geuvadis allele-specific expression beyond the eQTL itself. Where the lead eQTL could not explain it,
  direction agreement was 52% (95% CI 47%-57%). The positive
  control, the lead eQTL allele, agreed 85%.
- **Improve fine-mapping as a prior.** No gain in ranking MPRA-validated variants on held-out chromosomes (AUPRC
  difference -0.003, 95% CI -0.0285 to 0.0199). On its own, the score separates MPRA emVars from other active
  variants with AUC 0.54.

## More

| | |
|---|---|
| [Tutorial (PDF)](https://github.com/AlsammanAlsamman/ASEbind/blob/main/docs/ASEbind_tutorial.pdf) | install, predict, read the output, ASE test |
| [docs/CONFIG.md](https://github.com/AlsammanAlsamman/ASEbind/blob/main/docs/CONFIG.md) | configuration: YAML, command line, environment, HPC modules |
| [benchmarks/PHASE3_REPORT.md](https://github.com/AlsammanAlsamman/ASEbind/blob/main/benchmarks/PHASE3_REPORT.md) | the model on ADASTRA, every split |
| [scripts/hpc/](https://github.com/AlsammanAlsamman/ASEbind/blob/main/scripts/hpc/README.md) | retrain or re-run the validations on a SLURM cluster |

**Licence:** MIT. The model was trained on ADASTRA, HOCOMOCO v12, JASPAR 2024 and CIS-BP data; please cite those
resources too.

<sub>This README is generated by `benchmarks/make_readme.py`: every number above is read from a result file.</sub>
