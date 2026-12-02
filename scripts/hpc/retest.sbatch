#!/bin/bash -l
#SBATCH --job-name=asebind_retest
#SBATCH --time=10:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=8
#SBATCH --output=logs/retest_%j.out
# Phase 2 honest re-test: every model x every split, raw and cleaned SNPeBoT training table.
# Submit from a compute node (hpc-run.sh), never the login node:
#   hpc-run.sh 'sbatch ${ASEBIND_BASE:?set ASEBIND_BASE}/code/scripts/hpc/retest.sbatch'
# Optional env: OUT (result dir), SEEDS (default 0,1,2), MODELS, SPLITS.
# by_cell_line is left out: SNPeBoT records cell lines only for "none" rows (benchmarks/REPORT.md, section 2).
set -euo pipefail
BASE=${ASEBIND_BASE:?set ASEBIND_BASE to the project folder on the cluster}
DATA=${SNPEBOT_DIR:?set SNPEBOT_DIR to your own SNPeBoT clone}/Data_and_Training
OUT=${OUT:-$BASE/results/retest_v1}
SEEDS=${SEEDS:-0,1,2}
SPLITS=${SPLITS:-snpebot_random,random_row,by_snp,by_tf,by_chrom}
module load python/3.10
unset PYTHONPATH PYTHONHOME
export PIP_CACHE_DIR=$BASE/.pipcache TMPDIR=$BASE/tmp PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} TF_NUM_INTRAOP_THREADS=${SLURM_CPUS_PER_TASK:-8} TF_CPP_MIN_LOG_LEVEL=2
"$BASE/env/bin/python" -m pip install -q -e "$BASE/code[dev,cnn]"
"$BASE/env/bin/python" -c "import tensorflow as tf, sklearn; print('tf', tf.__version__, 'sklearn', sklearn.__version__)"
echo "== host $(hostname) job ${SLURM_JOB_ID:-none} out $OUT"
"$BASE/env/bin/asebind" benchmark retest --data "$DATA/Processed_ASB_data.csv" --sequences "$DATA/ASB_sequences.tsv" \
    --out "$OUT" --seeds "$SEEDS" --splits "$SPLITS" ${MODELS:+--models "$MODELS"}
echo RETESTDONE
