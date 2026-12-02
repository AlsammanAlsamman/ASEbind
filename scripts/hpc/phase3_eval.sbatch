#!/bin/bash -l
#SBATCH --job-name=asebind_p3eval
#SBATCH --time=16:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/phase3_eval_%A_%a.out
# Phase 3 grouped evaluation as a SLURM array: task i runs unit i (one split x fold x model) and saves it in
# $OUT/eval/parts; a finished unit is skipped on resubmission. Merge afterwards with phase3_merge.sbatch.
# Units: asebind model evaluate --data $OUT/features.tsv.gz --out $OUT/eval --count-units  (60 by default).
# The package must already be installed in $BASE/env (phase3.sbatch does it); no pip here, tasks run at once.
# Submit from a compute node (hpc-run.sh):
#   sbatch --array=0-59%12 ${ASEBIND_BASE:?set ASEBIND_BASE}/code/scripts/hpc/phase3_eval.sbatch
set -euo pipefail
BASE=${ASEBIND_BASE:?set ASEBIND_BASE to the project folder on the cluster}
OUT=${OUT:-$BASE/results/phase3_v1}
# DATA / EVAL / MODELS: which features table, output folder and models (defaults: the Phase 3 v1 run)
DATA=${DATA:-$OUT/features.tsv.gz}
EVAL=${EVAL:-$OUT/eval}
MODELS=${MODELS:-pwm_delta_lr,hgb,asebind,asebind_pwm_only}
module load python/3.10
unset PYTHONPATH PYTHONHOME
export TMPDIR=$BASE/tmp PYTHONNOUSERSITE=1 ASEBIND_RESOURCES__DIR=$BASE/resources
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
echo "== host $(hostname) job ${SLURM_ARRAY_JOB_ID:-none}_${SLURM_ARRAY_TASK_ID:-none} $(date)"
"$BASE/env/bin/asebind" model evaluate --data "$DATA" --out "$EVAL" --models "$MODELS" \
    --task "${SLURM_ARRAY_TASK_ID:?run as an array}"
echo "UNITDONE $(date)"
