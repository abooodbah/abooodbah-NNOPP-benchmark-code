#!/bin/bash
#SBATCH -J nnopp-pvc-ladder1
#SBATCH -o nnopp-pvc-ladder1.%j.out
#SBATCH -e nnopp-pvc-ladder1.%j.err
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
LAD=$SCRATCH/nnopp-pvc/ladder1
mkdir -p $LAD

echo "power tooling: xpu-smi absent on compute nodes; PVC power recorded as tooling_unavailable"

echo "=== fabric env on compute node"
env | grep -E "^FI_|^CCL_|^I_MPI|^PSM" | sort
$SCRATCH/nnopp-pvc/venv/bin/fi_info -l 2>&1 | head -8
$SCRATCH/nnopp-pvc/venv/bin/fi_info -p tcp 2>&1 | head -4

WINNER=""
echo "=== GATE native: FI_PROVIDER=tcp;ofi_rxm CCL_ATL_HMEM=0"
if env "FI_PROVIDER=tcp;ofi_rxm" CCL_ATL_HMEM=0 timeout 300 torchrun --standalone \
    --nproc_per_node 2 pvc_anchor_bench.py --mode ddp --config-id gate_rxm \
    --repeat-id g01 --output-dir $LAD/gate_rxm --node-count 1 \
    --warmup-steps 1 --measured-steps 3; then
  WINNER=native
  export FI_PROVIDER="tcp;ofi_rxm" CCL_ATL_HMEM=0
else
  echo "=== GATE gloo fallback (host-staged reference DDP)"
  if timeout 300 torchrun --standalone --nproc_per_node 2 pvc_anchor_bench.py \
      --mode ddp --config-id gate_gloo --repeat-id g01 --output-dir $LAD/gate_gloo \
      --node-count 1 --warmup-steps 1 --measured-steps 3 --dist-backend gloo; then
    WINNER=gloo
  fi
fi
[ -z "$WINNER" ] && { echo GATE_FAIL_ALL; exit 0; }
echo "GATE_PASS winner=$WINNER"

EXTRA=""
[ "$WINNER" = "gloo" ] && EXTRA="--dist-backend gloo"

run3 () {  # mode nproc config extra...
  local MODE=$1 NP=$2 CFG=$3; shift 3
  for R in r01 r02 r03; do
    timeout 420 torchrun --standalone --nproc_per_node $NP pvc_anchor_bench.py \
      --mode $MODE --config-id $CFG --repeat-id $R --output-dir $LAD/$CFG/$R \
      --node-count 1 $EXTRA "$@" || echo "CONFIG_FAIL $CFG $R"
  done
}

for S in 1 2 4 8; do run3 ddp $S pvc_ddp_single_node_scale_$S; done
for S in 1 2 4 8; do run3 tp  $S pvc_tp_single_node_scale_$S;  done
for S in 2 4 8;   do run3 pp  $S pvc_pp_single_node_scale_$S --pipeline-stages $S --pipeline-microbatches $((2*S)); done

echo "=== LADDER1 COMPLETE"
