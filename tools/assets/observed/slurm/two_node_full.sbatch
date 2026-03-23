#!/bin/bash
#SBATCH --job-name=observed_tn_unit
#SBATCH --nodes=2
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --time=01:50:00
#SBATCH --output=results/observed/batch_v1/slurm_logs/%x_%j.out
#SBATCH --error=results/observed/batch_v1/slurm_logs/%x_%j.err

set -euo pipefail

ROOT_DIR="${NNOPP_OBSERVED_REPO_ROOT:-${SLURM_SUBMIT_DIR:-}}"
if [[ -z "$ROOT_DIR" ]]; then
  ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
fi
cd "$ROOT_DIR"

RUNTIME_ROOT="${NNOPP_OBSERVED_RUNTIME_ROOT:-$ROOT_DIR/results/observed/batch_v1}"
mkdir -p "$RUNTIME_ROOT/slurm_logs"

: "${NNOPP_OBSERVED_PLAN_NAME:?NNOPP_OBSERVED_PLAN_NAME must be set by the controller-side submitter.}"
: "${NNOPP_OBSERVED_CONFIG_ID:?NNOPP_OBSERVED_CONFIG_ID must be set by the controller-side submitter.}"
: "${NNOPP_OBSERVED_TRIAL_INDEX:?NNOPP_OBSERVED_TRIAL_INDEX must be set by the controller-side submitter.}"

source "$ROOT_DIR/tools/assets/observed/bootstrap_observed_env.sh"

python "$ROOT_DIR/tools/run_slurm_unit.py" \
  --plan "$NNOPP_OBSERVED_PLAN_NAME" \
  --plan-file "${NNOPP_OBSERVED_PLAN_FILE:-$ROOT_DIR/tools/assets/observed/plans/execution_matrix_v1.json}" \
  --runtime-root "$RUNTIME_ROOT" \
  --config-id "$NNOPP_OBSERVED_CONFIG_ID" \
  --trial-index "$NNOPP_OBSERVED_TRIAL_INDEX" \
  --execute
