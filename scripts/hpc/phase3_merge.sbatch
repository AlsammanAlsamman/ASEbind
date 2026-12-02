#!/bin/bash -l
#SBATCH --job-name=asebind_p3merge
#SBATCH --time=02:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=2
#SBATCH --output=logs/phase3_merge_%j.out
# Merges the finished evaluation units ($OUT/eval/parts) into the phase3_* tables; fails if a unit is missing.
# Submit after the array (from a compute node):  sbatch --dependency=afterok:<array job> phase3_merge.sbatch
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
"$BASE/env/bin/asebind" model evaluate --data "$DATA" --out "$EVAL" --models "$MODELS" --merge-only
echo MERGEDONE
