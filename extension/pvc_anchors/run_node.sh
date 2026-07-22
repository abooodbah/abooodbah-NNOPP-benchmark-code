#!/bin/bash
# Per-node torchrun wrapper for the two-node PVC ladder.
# Args: nproc_per_node head port mode config repeat outdir [extra bench args...]
PER=$1; HEAD=$2; PORT=$3; MODE=$4; CFG=$5; REP=$6; LAD=$7; shift 7

cd $SCRATCH/nnopp-pvc
source venv/bin/activate
export LD_LIBRARY_PATH=$SCRATCH/nnopp-pvc/venv/lib:$SCRATCH/nnopp-pvc/venv/lib/python3.12/site-packages/torch/lib:$LD_LIBRARY_PATH
export ZE_FLAT_DEVICE_HIERARCHY=FLAT
unset FI_PROVIDER FI_PROVIDER_PATH CCL_ROOT CCL_CONFIGURATION
unset I_MPI_ROOT I_MPI_STARTUP_MODE I_MPI_HYDRA_BOOTSTRAP I_MPI_HYDRA_BOOTSTRAP_EXEC_EXTRA_ARGS
# Slurm's PMI environment makes oneCCL probe MPI init inside torchrun workers
# (write_line PMI errors, internal_Init_thread abort). Scrub PMI and declare
# no external process launcher so rendezvous stays with torchrun/c10d.
unset PMI_FD PMI_RANK PMI_SIZE PMI_JOBID $(env | grep -oE "^PMIX_[A-Z_]+" | tr "\n" " ")
export CCL_PROCESS_LAUNCHER=none
export CCL_ATL_TRANSPORT=ofi
export CCL_ZE_IPC_EXCHANGE=sockets

exec torchrun --nnodes 2 --nproc_per_node $PER \
  --rdzv_backend c10d --rdzv_endpoint $HEAD:$PORT --rdzv_id "${SLURM_JOB_ID}_${CFG}_${REP}" \
  pvc_anchor_bench.py --mode $MODE --config-id $CFG --repeat-id $REP \
  --output-dir $LAD/$CFG/$REP --node-count 2 "$@"
