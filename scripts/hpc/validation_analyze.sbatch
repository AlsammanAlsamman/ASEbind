#!/bin/bash -l
#SBATCH --job-name=asebind_val_ana
#SBATCH --time=12:00:00
#SBATCH --mem=128G
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/validation_analyze_%j.out
# I-36 / I-37: merge the predictions, haplotype-level ASE, then both analyses.
set -euo pipefail
BASE=${ASEBIND_BASE:?set ASEBIND_BASE to the project folder on the cluster}
RES=$BASE/resources
OUT=${OUT:-$BASE/results/validation_v1}
module load python/3.10
unset PYTHONPATH PYTHONHOME
export TMPDIR=$BASE/tmp PYTHONNOUSERSITE=1
cd "$TMPDIR"
PY="$BASE/env/bin/python"
V=$BASE/code/benchmarks/validation
if [ ! -f "$OUT/predictions.tsv.gz" ]; then
  "$PY" -I -c "
import sys, glob, pandas as pd
fs = sorted(glob.glob(sys.argv[1] + '/chunk_*/asebind_predictions.tsv'))
cols = ['id', 'tf', 'base_allele', 'effect_allele', 'p_gained', 'p_lost', 'p_none', 'tier', 'motif_lp_base', 'motif_lp_effect']
pd.concat([pd.read_csv(f, sep='\t', usecols=cols) for f in fs]).to_csv(sys.argv[2], sep='\t', index=False, float_format='%.5g')
print(len(fs), 'chunks merged')
" "$OUT/pred" "$OUT/predictions.tsv.gz"
fi
[ -f "$OUT/ase/ase_units.tsv" ] || "$PY" -I "$V/prepare_ase.py" "$RES/geuvadis" "$OUT/prep" "$OUT/ase"
"$PY" -I "$V/analyze_ase.py" "$OUT/predictions.tsv.gz" "$OUT/ase/haplotypes.tsv" "$OUT/ase/ase_units.tsv" \
    "$OUT/ase/lead_control.tsv" "$OUT/i36"
"$PY" -I "$V/tewhey_finemap.py" "$RES/tewhey2016_mpra" "$OUT/prep" "$OUT/predictions.tsv.gz" "$OUT/i37"
echo VALANADONE
