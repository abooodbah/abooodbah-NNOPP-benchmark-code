#!/bin/bash
#SBATCH --job-name=observed_tn_smoke_unit
#SBATCH --nodes=2
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --time=00:35:00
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
mkdir -p "$RUNTIME_ROOT/smoke_logs"

: "${NNOPP_OBSERVED_SMOKE_KIND:?NNOPP_OBSERVED_SMOKE_KIND must be set by the controller-side submitter.}"
: "${NNOPP_OBSERVED_WORLD_SIZE:?NNOPP_OBSERVED_WORLD_SIZE must be set by the controller-side submitter.}"

source "$ROOT_DIR/tools/assets/observed/bootstrap_observed_env.sh"

python "$ROOT_DIR/tools/run_smoke_unit.py" \
  --runtime-root "$RUNTIME_ROOT" \
  --smoke-kind "$NNOPP_OBSERVED_SMOKE_KIND" \
  --world-size "$NNOPP_OBSERVED_WORLD_SIZE" \
  --node-count 2 \
  --master-port "${NNOPP_OBSERVED_MASTER_PORT:-29500}" \
  --execute
