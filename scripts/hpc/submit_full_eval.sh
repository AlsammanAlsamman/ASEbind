#!/bin/bash -l
# Set up eval_full (reusing finished units from eval_oth) and submit the array + merge.
set -euo pipefail
BASE=${ASEBIND_BASE:?set ASEBIND_BASE to the project folder on the cluster}
OUT=$BASE/results/phase3_v1
export DATA=$OUT/features_oth_anc_cons.tsv.gz
export EVAL=$OUT/eval_full
export MODELS=pwm_delta_lr,hgb,asebind,asebind_pwm_only,asebind+oth,asebind+anc,asebind+cons,asebind+oth+anc+cons
module load python/3.10
unset PYTHONPATH PYTHONHOME
export TMPDIR=$BASE/tmp PYTHONNOUSERSITE=1 ASEBIND_RESOURCES__DIR=$BASE/resources
mkdir -p "$EVAL/parts"
for f in "$OUT"/eval_oth/parts/*.folds.tsv; do
  b=$(basename "$f" .folds.tsv)
  [ -e "$EVAL/parts/$b.folds.tsv" ] && continue
  ln -s "$OUT/eval_oth/parts/$b.pred.tsv.gz" "$EVAL/parts/$b.pred.tsv.gz"
  ln -s "$f" "$EVAL/parts/$b.folds.tsv"
done
echo "reused: $(ls "$EVAL"/parts/*.folds.tsv | wc -l)"
N=$("$BASE/env/bin/asebind" model evaluate --data "$DATA" --out "$EVAL" --models "$MODELS" --count-units | tail -1)
echo "units: $N"
A=$(sbatch --parsable --array=0-$((N-1))%12 $BASE/code/scripts/hpc/phase3_eval.sbatch)
M=$(sbatch --parsable --dependency=afterok:$A $BASE/code/scripts/hpc/phase3_merge.sbatch)
echo "array $A merge $M"
