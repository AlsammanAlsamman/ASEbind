#!/bin/bash -l
#SBATCH --job-name=asebind_fetch_evo
#SBATCH --time=12:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=2
#SBATCH --output=logs/fetch_evolution_%j.out
# I-31 / I-32 downloads (approved 2026-12-01): conservation bigWigs (~19.5 GB) and ancestral alleles (~0.9 GB),
# plus pyBigWig (the optional `evolution` extra) in the shared env. Submit from a compute node.
set -euo pipefail
BASE=${ASEBIND_BASE:?set ASEBIND_BASE to the project folder on the cluster}
module load python/3.10
unset PYTHONPATH PYTHONHOME
export PIP_CACHE_DIR=$BASE/.pipcache TMPDIR=$BASE/tmp PYTHONNOUSERSITE=1 ASEBIND_RESOURCES__DIR=$BASE/resources
"$BASE/env/bin/python" -m pip install -q "pyBigWig>=0.3.22"
"$BASE/env/bin/python" -c "import pyBigWig; print('pyBigWig', pyBigWig.numpy)"
for r in ${RESOURCES:-ancestral_grch38 phylop100_hg38 zoonomia241_phylop_hg38}; do
    [ -f "$BASE/resources/$r/manifest.json" ] || "$BASE/env/bin/asebind" fetch "$r"
done
"$BASE/env/bin/asebind" fetch --list
echo FETCHEVODONE
