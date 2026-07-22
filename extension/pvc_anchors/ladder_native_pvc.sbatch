#!/bin/bash
#SBATCH -J nnopp-pvc-native
#SBATCH -o nnopp-pvc-native.%j.out
#SBATCH -e nnopp-pvc-native.%j.err
#SBATCH -p pvc
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=96
#SBATCH -t 01:00:00

set -x
cd $SCRATCH/nnopp-pvc
source venv/bin/activate
export LD_LIBRARY_PATH=$SCRATCH/nnopp-pvc/venv/lib:$SCRATCH/nnopp-pvc/venv/lib/python3.12/site-packages/torch/lib:$LD_LIBRARY_PATH
export ZE_FLAT_DEVICE_HIERARCHY=FLAT
# TACC injects Intel MPI fabric settings that break the wheel-installed oneCCL
# (FI_PROVIDER=opx forces an Omni-Path provider the bundled libfabric cannot
# open, and CCL_ROOT points at the system's 2021.11 tree). Scrub them so the
# venv stack resolves its own runtime. This mismatch is itself recorded as a
# portability finding.
unset FI_PROVIDER FI_PROVIDER_PATH CCL_ROOT CCL_CONFIGURATION
unset I_MPI_ROOT I_MPI_STARTUP_MODE I_MPI_HYDRA_BOOTSTRAP I_MPI_HYDRA_BOOTSTRAP_EXEC_EXTRA_ARGS
# Level Zero IPC via pidfd is blocked on these nodes (ze_fd_manager
# convert_fd_pidfd failure); exchange device handles over sockets instead.
export CCL_ZE_IPC_EXCHANGE=sockets
LAD=$SCRATCH/nnopp-pvc/ladder_native
mkdir -p $LAD

echo "=== scrubbed env check"
env | grep -E "^FI_|^CCL_|^I_MPI" | sort || echo "fabric env clean"

echo "=== GATE native scrubbed: ddp2"
timeout 300 torchrun --standalone --nproc_per_node 2 pvc_anchor_bench.py \
  --mode ddp --config-id gate_native --repeat-id g01 --output-dir $LAD/gate \
  --node-count 1 --warmup-steps 1 --measured-steps 3 || { echo NATIVE_GATE_FAIL; exit 0; }
echo NATIVE_GATE_PASS

run3 () {
  local MODE=$1 NP=$2 CFG=$3; shift 3
  for R in r01 r02 r03; do
    timeout 420 torchrun --standalone --nproc_per_node $NP pvc_anchor_bench.py \
      --mode $MODE --config-id $CFG --repeat-id $R --output-dir $LAD/$CFG/$R \
      --node-count 1 "$@" || echo "CONFIG_FAIL $CFG $R"
  done
}

for S in 1 2 4 8; do run3 ddp $S pvc_ddp_single_node_scale_$S; done
for S in 1 2 4 8; do run3 tp  $S pvc_tp_single_node_scale_$S;  done
for S in 2 4 8;   do run3 pp  $S pvc_pp_single_node_scale_$S --pipeline-stages $S --pipeline-microbatches $((2*S)); done

echo "=== NATIVE LADDER COMPLETE"
