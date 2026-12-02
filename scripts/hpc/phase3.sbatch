#!/bin/bash -l
#SBATCH --job-name=asebind_phase3
#SBATCH --time=36:00:00
#SBATCH --mem=96G
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/phase3_%j.out
# Phase 2b + 3: resources -> ADASTRA labels -> our features -> grouped evaluation -> final model.
# Every step is skipped when its output exists, so a resubmission continues where it stopped.
# Submit from a compute node (hpc-run.sh), never the login node:
#   hpc-run.sh 'sbatch ${ASEBIND_BASE:?set ASEBIND_BASE}/code/scripts/hpc/phase3.sbatch'
set -euo pipefail
BASE=${ASEBIND_BASE:?set ASEBIND_BASE to the project folder on the cluster}
RES=$BASE/resources
OUT=${OUT:-$BASE/results/phase3_v1}
ESCORES=${SNPEBOT_DIR:?set SNPEBOT_DIR to your own SNPeBoT clone}/StandaloneGit/Resources/Escores_cisbp3.10.txt
module load python/3.10
unset PYTHONPATH PYTHONHOME
export PIP_CACHE_DIR=$BASE/.pipcache TMPDIR=$BASE/tmp PYTHONNOUSERSITE=1
export ASEBIND_RESOURCES__DIR=$RES OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
A="$BASE/env/bin/asebind"
[ "${SKIP_PIP:-0}" = 1 ] || "$BASE/env/bin/python" -m pip install -q -e "$BASE/code[dev]"
mkdir -p "$OUT"
echo "== host $(hostname) job ${SLURM_JOB_ID:-none} out $OUT $(date)"

# 1. resources (ADASTRA zip was downloaded from a workstation: Zenodo refuses the cluster; fetch re-checks md5)
for r in hocomoco_v12 jaspar2024 hg19 hg38 adastra_mabel_v6.1; do
    [ -f "$RES/$r/manifest.json" ] || "$A" fetch "$r"
done
[ -f "$RES/cisbp_escores_3.10/manifest.json" ] || "$A" fetch cisbp_escores_3.10 --register "$ESCORES"
[ -f "$RES/cisbp_escores_3.10/cache/escores.npy" ] && [ -f "$RES/cisbp_escores_3.10/cache/kmers.txt" ] || "$A" model escore-cache
"$A" fetch --list

# 2. labels from ADASTRA (every TF with a motif in HOCOMOCO v12 / JASPAR 2024)
[ -f "$OUT/labels.tsv.gz" ] || "$A" model labels --adastra-tf-dir "$RES/adastra_mabel_v6.1/TF" --out "$OUT/labels.tsv.gz"

# 3. our features on hg38
[ -f "$OUT/features.tsv.gz" ] || "$A" model features --labels "$OUT/labels.tsv.gz" --build GRCh38 \
    --out "$OUT/features.tsv.gz" --workers "${SLURM_CPUS_PER_TASK:-16}"

# 4. grouped evaluation (SKIP_EVAL=1 when it runs as the phase3_eval.sbatch array instead), 5. final model
[ -f "$OUT/eval/phase3_summary.tsv" ] || [ "${SKIP_EVAL:-0}" = 1 ] ||
    "$A" model evaluate --data "$OUT/features.tsv.gz" --out "$OUT/eval"
[ -f "$RES/models/asebind-v1/model.joblib" ] || "$A" model train --data "$OUT/features.tsv.gz"

# 6. checks: our features vs ADASTRA's motif annotation and vs SNPeBoT's features
"$BASE/env/bin/python" "$BASE/code/benchmarks/phase3_checks.py" "$OUT" \
    ${SNPEBOT_DIR:?set SNPEBOT_DIR to your own SNPeBoT clone}/Data_and_Training/Processed_ASB_data.csv
echo PHASE3DONE
