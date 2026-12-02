#!/bin/bash -l
#SBATCH --job-name=asebind_val_prep
#SBATCH --time=12:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/validation_prep_%j.out
# I-36 / I-37 real-data tests, step 1: variants, genotypes (benchmarks/validation/prepare_variants.py), then the
# variants split into NCHUNK chunks for the predict array.
set -euo pipefail
BASE=${ASEBIND_BASE:?set ASEBIND_BASE to the project folder on the cluster}
RES=$BASE/resources
OUT=${OUT:-$BASE/results/validation_v1}
NCHUNK=${NCHUNK:-80}
module load python/3.10 bcftools/1.24
unset PYTHONPATH PYTHONHOME
export TMPDIR=$BASE/tmp PYTHONNOUSERSITE=1
cd "$TMPDIR"
"$BASE/env/bin/python" -I "$BASE/code/benchmarks/validation/prepare_variants.py" "$RES/geuvadis" \
    "$RES/tewhey2016_mpra" "$OUT/prep"
mkdir -p "$OUT/chunks"
"$BASE/env/bin/python" -I -c "
import sys, numpy as np, pandas as pd
v = pd.read_csv(sys.argv[1], sep='\t', dtype=str)
for i, part in enumerate(np.array_split(v, int(sys.argv[3]))):
    part.to_csv(f'{sys.argv[2]}/chunk_{i}.tsv', sep='\t', index=False)
print(len(v), 'variants in', sys.argv[3], 'chunks')
" "$OUT/prep/variants.tsv" "$OUT/chunks" "$NCHUNK"
echo VALPREPDONE
