#!/bin/bash
#SBATCH -J nnopp-pvc-drmfd
#SBATCH -o nnopp-pvc-drmfd.%j.out
#SBATCH -e nnopp-pvc-drmfd.%j.err
#SBATCH -p pvc
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=96
#SBATCH -t 00:40:00

set -x
cd $SCRATCH/nnopp-pvc
source venv/bin/activate
export LD_LIBRARY_PATH=$SCRATCH/nnopp-pvc/venv/lib:$SCRATCH/nnopp-pvc/venv/lib/python3.12/site-packages/torch/lib:$LD_LIBRARY_PATH
export ZE_FLAT_DEVICE_HIERARCHY=FLAT
unset FI_PROVIDER FI_PROVIDER_PATH CCL_ROOT CCL_CONFIGURATION
unset I_MPI_ROOT I_MPI_STARTUP_MODE I_MPI_HYDRA_BOOTSTRAP I_MPI_HYDRA_BOOTSTRAP_EXEC_EXTRA_ARGS
# sockets IPC covers collectives but not pt2pt (TP/PP); pidfd is blocked on
# these nodes; drmfd exchanges device handles through /dev/dri render nodes.
export CCL_ZE_IPC_EXCHANGE=drmfd
LAD=$SCRATCH/nnopp-pvc/ladder_native
mkdir -p $LAD
ls -la /dev/dri | head -6

echo "=== GATE tp2 drmfd"
timeout 300 torchrun --standalone --nproc_per_node 2 pvc_anchor_bench.py \
  --mode tp --config-id gate_tp2_drmfd --repeat-id g01 --output-dir $LAD/gate_tp2_drmfd \
  --node-count 1 --warmup-steps 1 --measured-steps 3 || { echo DRMFD_GATE_FAIL; exit 0; }
echo DRMFD_GATE_PASS

run3 () {
  local MODE=$1 NP=$2 CFG=$3; shift 3
  for R in r01 r02 r03; do
    timeout 420 torchrun --standalone --nproc_per_node $NP pvc_anchor_bench.py \
      --mode $MODE --config-id $CFG --repeat-id $R --output-dir $LAD/$CFG/$R \
      --node-count 1 "$@" || echo "CONFIG_FAIL $CFG $R"
  done
}

for S in 2 4 8; do run3 tp $S pvc_tp_single_node_scale_$S; done
for S in 2 4 8; do run3 pp $S pvc_pp_single_node_scale_$S --pipeline-stages $S --pipeline-microbatches $((2*S)); done
# DDP under drmfd for apples-to-apples IPC-mode comparison at scale 8
run3 ddp 8 pvc_ddp_drmfd_check_scale_8

echo "=== DRMFD LADDER COMPLETE"
