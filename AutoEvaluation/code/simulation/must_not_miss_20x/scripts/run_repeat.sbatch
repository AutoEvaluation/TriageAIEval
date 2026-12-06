#!/usr/bin/env bash
#SBATCH --partition=common
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=04:00:00
# Usage: sbatch --array=1-20 run_repeat.sbatch PLT|rPLT
# Requires TRIAGE_EXPERIMENT (experiment directory holding experiment_manifest.json),
# TRIAGE_CODE (this scripts directory) and the OpenAI credentials in the environment.
set -euo pipefail
umask 077
: "${TRIAGE_EXPERIMENT:?set TRIAGE_EXPERIMENT}"
: "${TRIAGE_CODE:?set TRIAGE_CODE}"
TRIAGE_PYTHON=${TRIAGE_PYTHON:-python3}
TRIAGE_PIPELINE=$1
TRIAGE_REPEAT=${SLURM_ARRAY_TASK_ID:-${2:-1}}
exec "$TRIAGE_PYTHON" "$TRIAGE_CODE/run_one_repeat.py" \
    --experiment "$TRIAGE_EXPERIMENT" --pipeline "$TRIAGE_PIPELINE" --repeat "$TRIAGE_REPEAT"
