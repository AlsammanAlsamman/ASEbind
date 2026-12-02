#!/bin/bash -l
#SBATCH --job-name=asebind_addfeat
#SBATCH --time=08:00:00
#SBATCH --mem=96G
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/phase3_addfeat_%j.out
# Adds an optional feature set to the Phase 3 features table: SET=oth (I-35, other TFs' motifs at the SNP).
# IN (default features.tsv.gz) -> OUTF (default features_$SET.tsv.gz); same rows and order, new columns.
# Submit from a compute node:  sbatch --export=ALL,SET=oth phase3_addfeat.sbatch
set -euo pipefail
BASE=${ASEBIND_BASE:?set ASEBIND_BASE to the project folder on the cluster}
OUT=${OUT:-$BASE/results/phase3_v1}
SET=${SET:?set SET, e.g. oth}
IN=${IN:-$OUT/features.tsv.gz}
OUTF=${OUTF:-$OUT/features_$SET.tsv.gz}
module load python/3.10
unset PYTHONPATH PYTHONHOME
export TMPDIR=$BASE/tmp PYTHONNOUSERSITE=1 ASEBIND_RESOURCES__DIR=$BASE/resources
export OMP_NUM_THREADS=1
echo "== host $(hostname) job ${SLURM_JOB_ID:-none} set $SET $(date)"
"$BASE/env/bin/asebind" model add-features --data "$IN" --set "$SET" --build GRCh38 --out "$OUTF" \
    --workers "${SLURM_CPUS_PER_TASK:-16}"
echo "ADDFEATDONE $(date)"
