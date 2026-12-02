#!/bin/bash -l
#SBATCH --job-name=asebind_p3train
#SBATCH --time=12:00:00
#SBATCH --mem=96G
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/phase3_train_%j.out
# Final model on all labelled rows. DATA: features table; MODEL_TYPE: asebind or asebind+<set>[+<set>];
# NAME: folder under resources/models. The package is installed editable in $BASE/env (code synced to $BASE/code).
# Submit from a compute node (hpc-run.sh):
#   DATA=... MODEL_TYPE=asebind+oth NAME=asebind-v2-oth sbatch phase3_train.sbatch
set -euo pipefail
BASE=${ASEBIND_BASE:?set ASEBIND_BASE to the project folder on the cluster}
OUT=$BASE/results/phase3_v1
DATA=${DATA:-$OUT/features_oth.tsv.gz}
MODEL_TYPE=${MODEL_TYPE:-asebind+oth}
NAME=${NAME:-asebind-v2-oth}
module load python/3.10
unset PYTHONPATH PYTHONHOME
export TMPDIR=$BASE/tmp PYTHONNOUSERSITE=1 ASEBIND_RESOURCES__DIR=$BASE/resources
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
echo "== host $(hostname) job ${SLURM_JOB_ID:-none} $(date) model $MODEL_TYPE data $DATA"
"$BASE/env/bin/asebind" model train --data "$DATA" --model-type "$MODEL_TYPE" \
    --out "$BASE/resources/models/$NAME/model.joblib"
echo "TRAINDONE $(date)"
