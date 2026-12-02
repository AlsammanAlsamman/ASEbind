# Configuration design

Goal: one way to set everything, usable on a laptop and on an HPC cluster, from YAML or the command line.

## Precedence (later wins)

1. Built-in defaults
2. YAML file: `--config path.yaml`, else `./asebind.yaml`, else `~/.config/asebind/config.yaml`
3. Environment variables `ASEBIND_<SECTION>__<KEY>` (e.g. `ASEBIND_TOOLS__FIMO__MODULE=meme/5.1.1`)
4. Command-line options, including a generic override `--set tools.fimo.module=meme/5.1.1` (repeatable)

`asebind config show` prints the resolved config and the source of every value. `asebind config init` writes a
commented example (`config/asebind.example.yaml`).

## External tools

Each tool entry can say how to find it; the first that works is used, and `asebind doctor` reports which:

```yaml
tools:
  fimo:
    path: null            # explicit executable or bin directory
    module: meme/5.1.1    # HPC environment module: runs `module load meme/5.1.1` in the subprocess shell
    conda_env: null       # name or prefix: runs via `conda run -p ...`
    container: null       # optional: docker/apptainer image
    # if all are null: look on PATH
```

On the command line: `--tool fimo=/usr/local/analysis/meme/5.1.1/bin/fimo` or `--tool-module fimo=meme/5.1.1`.
Module loading runs inside a login-style shell for that subprocess only (`bash -lc "module load X && fimo ..."`),
because non-interactive shells often lack the `module` function. After `module load python`, unset PYTHONPATH and
PYTHONHOME in child Python processes.

## Executor

```yaml
executor:
  kind: local            # local | slurm
  workers: 4
  slurm:
    account: null
    partition: null
    time: "02:00:00"
    mem: 8G
    cpus: 4
    array_chunk: 20       # TFs per array task
    extra: []             # extra sbatch flags
```

Work directories are per task (I-2). Never submit from inside the package without `executor.kind: slurm` being set.

## Resources and caches

```yaml
resources:
  dir: ~/.cache/asebind        # put on scratch on clusters with small home quotas
  cisbp_release: "3.10"
  genome: {build: GRCh37, fasta: null}   # fasta path or fetched by `asebind fetch genome`
tmp_dir: null                  # defaults to system temp; set on scratch on HPC
```

`asebind fetch NAME` downloads into `<resources.dir>/<NAME>/` and writes `manifest.json` (URL, release, licence,
size, provider md5 checked when published, sha256). Known names: `hocomoco_v12`, `jaspar2024`, `hg19`, `hg38`
(unpacked and indexed), `adastra_mabel_v6.1` (Zenodo refuses some cluster networks: fetch from a workstation into the
same shared directory), `cisbp_escores_3.10` (download by hand, then `asebind fetch cisbp_escores_3.10 --register
PATH`; `asebind model escore-cache` converts it once to a memory-mapped matrix). The genome for `input.build` is
`resources.genome.fasta` when its build matches, else the fetched `hg19` / `hg38`.

## Model

```yaml
model:
  name: asebind-v1     # trained model is <resources.dir>/models/<name>/model.joblib unless path is set
  path: null
```

On a cluster, point `ASEBIND_RESOURCES__DIR` at a shared folder (e.g. `$ASEBIND_BASE/resources`) so every job uses the same downloads.
