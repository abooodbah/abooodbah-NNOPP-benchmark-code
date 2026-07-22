#!/bin/bash
#SBATCH -J nnopp-pvc-comm
#SBATCH -o nnopp-pvc-comm.%j.out
#SBATCH -e nnopp-pvc-comm.%j.err
#SBATCH -p pvc
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=96
#SBATCH -t 00:30:00

set -x
cd $SCRATCH/nnopp-pvc
source venv/bin/activate
export LD_LIBRARY_PATH=$SCRATCH/nnopp-pvc/venv/lib:$SCRATCH/nnopp-pvc/venv/lib/python3.12/site-packages/torch/lib:$LD_LIBRARY_PATH
export ZE_FLAT_DEVICE_HIERARCHY=FLAT
unset FI_PROVIDER FI_PROVIDER_PATH CCL_ROOT CCL_CONFIGURATION
unset I_MPI_ROOT I_MPI_STARTUP_MODE I_MPI_HYDRA_BOOTSTRAP I_MPI_HYDRA_BOOTSTRAP_EXEC_EXTRA_ARGS
export CCL_ZE_IPC_EXCHANGE=sockets
COMM=$SCRATCH/nnopp-pvc/comm
mkdir -p $COMM

for W in 2 4 8; do
  echo "=== comm bench world=$W"
  timeout 420 torchrun --standalone --nproc_per_node $W pvc_comm_bench.py \
    $COMM/comm_w$W.json || echo "COMM_FAIL w=$W"
done
echo "=== COMM BENCH COMPLETE"
