#!/bin/bash
#SBATCH -J nnopp-pvc-2node
#SBATCH -o nnopp-pvc-2node.%j.out
#SBATCH -e nnopp-pvc-2node.%j.err
#SBATCH -p pvc
#SBATCH -N 2
#SBATCH -n 2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=96
#SBATCH -t 00:50:00

set -x
cd $SCRATCH/nnopp-pvc
LAD=$SCRATCH/nnopp-pvc/ladder2
mkdir -p $LAD
HEAD=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -1)
PORT=$((20000 + SLURM_JOB_ID % 10000))

launch () {  # nproc_per_node mode config extra...
  local PER=$1 MODE=$2 CFG=$3; shift 3
  for R in r01 r02 r03; do
    srun --mpi=none --ntasks=2 --ntasks-per-node=1 bash $SCRATCH/nnopp-pvc/run_node.sh \
      $PER $HEAD $PORT $MODE $CFG $R $LAD "$@" || echo "CONFIG_FAIL $CFG $R"
    PORT=$((PORT + 1))
  done
}

echo "=== GATE two-node ddp world-4 (2 ranks/node)"
launch 2 ddp gate2n_ddp4
[ -f $LAD/gate2n_ddp4/r01/summary_metrics.json ] || \
[ -f $LAD/gate2n_ddp4/r02/summary_metrics.json ] || { echo GATE2N_FAIL; exit 0; }
echo GATE2N_PASS

launch 2 ddp pvc_ddp_multi_node_scale_4
launch 4 ddp pvc_ddp_multi_node_scale_8
launch 8 ddp pvc_ddp_multi_node_scale_16
launch 2 tp  pvc_tp_multi_node_scale_4
launch 4 tp  pvc_tp_multi_node_scale_8
launch 8 tp  pvc_tp_multi_node_scale_16
launch 2 pp  pvc_pp_multi_node_scale_4  --pipeline-stages 4  --pipeline-microbatches 8
launch 4 pp  pvc_pp_multi_node_scale_8  --pipeline-stages 8  --pipeline-microbatches 16
launch 8 pp  pvc_pp_multi_node_scale_16 --pipeline-stages 16 --pipeline-microbatches 32

echo "=== LADDER2 COMPLETE"
