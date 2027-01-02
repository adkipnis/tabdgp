#!/bin/bash
# one step of flat.py per job. submit from the repository root at the setup's commit, once
# `uv sync --group registry --group tabicl` and `flat.py plan` ran through Slurm and the log
# directory is made, with the site's partition and QOS and mixedbench's cache:
#   mkdir -p experiments/realism/flat-logs
#   job="sbatch -p <partition> -q <qos> --parsable"
#   step=experiments/realism/flat.sbatch
# both measures rewrite flat-real.csv, so they run one after the other, before every other step:
#   small=$($job --mem=16G $step measure --cache <cache>)
#   real=$($job --mem=80G -d afterok:$small $step measure --cache <cache> --large)
#   default=$($job --cpus-per-task=16 -d afterok:$real $step run default)
#   independent=$($job --cpus-per-task=16 -d afterok:$real $step run independent)
#   tabicl=$($job --cpus-per-task=16 -d afterok:$real $step run tabicl)
#   skills=$($job --cpus-per-task=32 --mem=160G -d afterok:$real $step predict --cache <cache>)
#   $job -d afterok:$default:$independent:$tabicl:$skills $step report
# the largest table's design holds 480 million cells
#SBATCH --job-name=realism
#SBATCH --cpus-per-task=1
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=experiments/realism/flat-logs/%j.log

# no sync per job, which concurrent jobs would race on in the shared .venv
export UV_NO_SYNC=1
# TabICL's prior picks y by the order of a set of names, which Python draws anew per process
export PYTHONHASHSEED=0
# a thread per process, since the steps run a process per CPU
export OMP_NUM_THREADS=1
# uv's lock file beside the logs: a node whose /tmp is broken fails every job
export TMPDIR="$PWD/experiments/realism/flat-logs/tmp"
mkdir -p "$TMPDIR"
uv run --group registry --group tabicl python experiments/realism/flat.py "$@"
