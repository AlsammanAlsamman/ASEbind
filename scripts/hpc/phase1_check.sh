#!/bin/bash -l
# Phase 1 check on the cluster : install ASEbind in a venv on the share, run the unit tests,
# `asebind doctor` (FIMO through `module load`) and `asebind config show`.
# Run through hpc-run.sh (srun) or sbatch, never on the login node:
#   HPC_SRUN_FLAGS="--time=00:30:00 --mem=4G --cpus-per-task=2" hpc-run.sh bash <share>/ASEbind/code/scripts/hpc/phase1_check.sh <share>/ASEbind
set -euo pipefail
BASE=${1:?usage: phase1_check.sh <base dir on the share>}
CODE=$BASE/code
module load python/3.10
unset PYTHONPATH PYTHONHOME
mkdir -p "$BASE/.pipcache" "$BASE/tmp" "$BASE/checks"
export PIP_CACHE_DIR=$BASE/.pipcache TMPDIR=$BASE/tmp PYTHONNOUSERSITE=1   # cluster home quota is full
[ -x "$BASE/env/bin/python" ] || python3 -m venv "$BASE/env"
"$BASE/env/bin/python" -m pip install -q --upgrade pip
"$BASE/env/bin/python" -m pip install -q -e "$CODE[dev]"
cd "$CODE"
echo "== host $(hostname)  job ${SLURM_JOB_ID:-none}"
"$BASE/env/bin/python" -m pytest -q -p no:cacheprovider
echo "== doctor"
"$BASE/env/bin/asebind" --set "resources.dir=$BASE/resources" --set "tmp_dir=$BASE/tmp" \
    doctor --out "$BASE/checks/phase1"
echo "== config show"
"$BASE/env/bin/asebind" --set "resources.dir=$BASE/resources" config show
echo PHASE1DONE
