#!/bin/bash
# one table per array task (axes.py run): its task in axes-runs/setup.json, its 51 vectors and its
# record. Submit from the repository root at the setup's commit, once `uv sync --group registry`
# and `axes.py plan` ran through Slurm, the log directory made, with the site's partition and QOS,
# mixedbench's cache and openml's:
#   mkdir -p experiments/fidelity/axes-runs/logs
#   sbatch -p <partition> -q <qos> --array=0-<tables - 1> experiments/fidelity/axes.sbatch \
#       <cache> <openml-cache>
# then, once the array has ended:
#   uv run --group registry python experiments/fidelity/axes.py collect
#SBATCH --job-name=axes
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=experiments/fidelity/axes-runs/logs/%A_%a.log

# no sync per task, which concurrent tasks would race on in the shared .venv
export UV_NO_SYNC=1
uv run --group registry python experiments/fidelity/axes.py run "$SLURM_ARRAY_TASK_ID" \
    --cache "$1" --openml-cache "$2"
