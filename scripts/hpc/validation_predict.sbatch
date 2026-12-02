#!/bin/bash -l
#SBATCH --job-name=asebind_val_pred
#SBATCH --time=12:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/validation_predict_%A_%a.out
# I-36 / I-37: asebind predict (model v2, asebind+oth, GRCh37 genome) on chunk $SLURM_ARRAY_TASK_ID.
set -euo pipefail
BASE=${ASEBIND_BASE:?set ASEBIND_BASE to the project folder on the cluster}
OUT=${OUT:-$BASE/results/validation_v1}
MODEL=${MODEL:-$BASE/resources/models/asebind-v2-oth/model.joblib}
i=${SLURM_ARRAY_TASK_ID:?run as an array}
module load python/3.10
unset PYTHONPATH PYTHONHOME
export TMPDIR=$BASE/tmp PYTHONNOUSERSITE=1 ASEBIND_RESOURCES__DIR=$BASE/resources
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
[ -f "$OUT/pred/chunk_$i/asebind_predictions.tsv" ] && { echo "chunk $i done"; exit 0; }
"$BASE/env/bin/asebind" --set input.build=GRCh37 --set "model.path=$MODEL" predict "$OUT/chunks/chunk_$i.tsv" \
    --out "$OUT/pred/chunk_$i" --workers "${SLURM_CPUS_PER_TASK:-16}"
echo PREDDONE
