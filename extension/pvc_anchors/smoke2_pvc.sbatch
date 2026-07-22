#!/bin/bash
#SBATCH -J nnopp-pvc-smoke2
#SBATCH -o nnopp-pvc-smoke2.%j.out
#SBATCH -e nnopp-pvc-smoke2.%j.err
#SBATCH -p pvc
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=96
#SBATCH -t 00:25:00

set -x
cd $SCRATCH/nnopp-pvc
source venv/bin/activate
export LD_LIBRARY_PATH=$SCRATCH/nnopp-pvc/venv/lib:$SCRATCH/nnopp-pvc/venv/lib/python3.12/site-packages/torch/lib:$LD_LIBRARY_PATH
export ZE_FLAT_DEVICE_HIERARCHY=FLAT
SMOKE=$SCRATCH/nnopp-pvc/smoke2
mkdir -p $SMOKE

echo "=== power tooling hunt"
command -v xpu-smi; ls /usr/bin/xpu-smi /opt/intel/oneapi/*/bin/xpu-smi 2>/dev/null
find /opt -maxdepth 4 -name "xpu-smi" 2>/dev/null | head -3
python - <<'EOF'
try:
    import pyzes
    print("pyzes import OK:", [a for a in dir(pyzes) if not a.startswith("_")][:12])
except Exception as e:
    print("pyzes probe:", type(e).__name__, e)
EOF

echo "=== FLAT device count"
python -c "import torch; print('devices', torch.xpu.device_count())"

echo "=== T1: ddp2 FI_PROVIDER=shm"
FI_PROVIDER=shm torchrun --standalone --nproc_per_node 2 pvc_anchor_bench.py \
  --mode ddp --config-id t1_ddp2_shm --repeat-id s01 --output-dir $SMOKE/t1 \
  --node-count 1 --warmup-steps 1 --measured-steps 3 && echo T1_PASS || echo T1_FAIL

echo "=== T2: ddp2 CCL_ATL_TRANSPORT=mpi"
CCL_ATL_TRANSPORT=mpi torchrun --standalone --nproc_per_node 2 pvc_anchor_bench.py \
  --mode ddp --config-id t2_ddp2_mpi --repeat-id s01 --output-dir $SMOKE/t2 \
  --node-count 1 --warmup-steps 1 --measured-steps 3 && echo T2_PASS || echo T2_FAIL

echo "=== T3: ddp8 shm (full FLAT node)"
FI_PROVIDER=shm torchrun --standalone --nproc_per_node 8 pvc_anchor_bench.py \
  --mode ddp --config-id t3_ddp8_shm --repeat-id s01 --output-dir $SMOKE/t3 \
  --node-count 1 --warmup-steps 1 --measured-steps 3 && echo T3_PASS || echo T3_FAIL

echo "=== T4: tp2 shm"
FI_PROVIDER=shm torchrun --standalone --nproc_per_node 2 pvc_anchor_bench.py \
  --mode tp --config-id t4_tp2_shm --repeat-id s01 --output-dir $SMOKE/t4 \
  --node-count 1 --warmup-steps 1 --measured-steps 3 && echo T4_PASS || echo T4_FAIL

echo "=== T5: pp2 shm"
FI_PROVIDER=shm torchrun --standalone --nproc_per_node 2 pvc_anchor_bench.py \
  --mode pp --config-id t5_pp2_shm --repeat-id s01 --output-dir $SMOKE/t5 \
  --node-count 1 --pipeline-stages 2 --pipeline-microbatches 4 \
  --warmup-steps 1 --measured-steps 3 && echo T5_PASS || echo T5_FAIL
head -c 400 $SMOKE/t5/failure_report.json 2>/dev/null

echo "=== SMOKE2 COMPLETE"
