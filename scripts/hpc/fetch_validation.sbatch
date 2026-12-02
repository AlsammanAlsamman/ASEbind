#!/bin/bash -l
#SBATCH --job-name=asebind_fetch_val
#SBATCH --time=24:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=2
#SBATCH --output=logs/fetch_validation_%j.out
# I-36 / I-37 downloads (approved 2026-12-02): Geuvadis ASE, eQTLs and phased genotypes (~30 GB, md5 checked),
# then a tabix index per genotype file. Submit from a compute node.
set -euo pipefail
BASE=${ASEBIND_BASE:?set ASEBIND_BASE to the project folder on the cluster}
module load python/3.10 htslib/1.21
unset PYTHONPATH PYTHONHOME
export TMPDIR=$BASE/tmp PYTHONNOUSERSITE=1 ASEBIND_RESOURCES__DIR=$BASE/resources
for r in ${RESOURCES:-geuvadis}; do
    [ -f "$BASE/resources/$r/manifest.json" ] || "$BASE/env/bin/asebind" fetch "$r"
done
for f in "$BASE"/resources/geuvadis/GEUVADIS.chr*.genotypes.vcf.gz; do
    [ -f "$f.tbi" ] || tabix -p vcf "$f" || echo "NOT BGZF: $f"
done
ls -la "$BASE/resources/geuvadis" | head -40
echo FETCHVALDONE
