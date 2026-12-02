# SLURM scripts

Batch scripts used to train and evaluate ASEbind on a SLURM cluster. They are written for one cluster's module names
(`python/3.10`, `htslib`, `bcftools`); adjust the `module load` lines for yours.

```
export ASEBIND_BASE=/path/to/ASEbind_work   # holds code/, env/ (virtualenv), resources/, results/, logs/, tmp/
cd "$ASEBIND_BASE" && mkdir -p logs tmp      # logs are written relative to the submit folder
sbatch code/scripts/hpc/phase3.sbatch        # labels + features + grouped CV (needs ADASTRA and CIS-BP E-scores)
sbatch code/scripts/hpc/phase3_train.sbatch  # final model
bash code/scripts/hpc/submit_validation.sh   # Geuvadis ASE + Tewhey MPRA tests (benchmarks/validation/)
```

`SNPEBOT_DIR` (only for the SNPeBoT re-test) points to your own clone of SNPeBoT; nothing from it is in this repository.
