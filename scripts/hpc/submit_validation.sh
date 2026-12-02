#!/bin/bash -l
# Submit the I-36 / I-37 real-data tests: prep -> predict array (NCHUNK) -> analysis. Run from a compute node.
set -euo pipefail
H=${ASEBIND_BASE:?set ASEBIND_BASE}/code/scripts/hpc
NCHUNK=${NCHUNK:-80}
export NCHUNK
P=$(sbatch --parsable ${DEP:+--dependency=afterok:$DEP} "$H/validation_prep.sbatch")
A=$(sbatch --parsable --dependency=afterok:$P --array=0-$((NCHUNK-1))%20 "$H/validation_predict.sbatch")
Z=$(sbatch --parsable --dependency=afterok:$A "$H/validation_analyze.sbatch")
echo "prep $P predict $A analyze $Z"
