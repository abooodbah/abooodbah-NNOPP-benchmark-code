#!/bin/bash
#SBATCH -J nnopp-pvc-smoke
#SBATCH -o nnopp-pvc-smoke.%j.out
#SBATCH -e nnopp-pvc-smoke.%j.err
#SBATCH -p pvc
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=96
#SBATCH -t 00:25:00

set -x
cd $SCRATCH/nnopp-pvc
source venv/bin/activate
export LD_LIBRARY_PATH=$SCRATCH/nnopp-pvc/venv/lib:$SCRATCH/nnopp-pvc/venv/lib/python3.12/site-packages/torch/lib:$LD_LIBRARY_PATH
SMOKE=$SCRATCH/nnopp-pvc/smoke
mkdir -p $SMOKE

echo "=== node: $(hostname)"
xpu-smi discovery 2>&1 | head -40 || echo "xpu-smi absent"
xpu-smi discovery -j > $SMOKE/xpu_discovery.json 2>/dev/null || true

echo "=== hierarchy probe"
for H in COMPOSITE FLAT; do
  ZE_FLAT_DEVICE_HIERARCHY=$H python - <<'EOF'
import os, time, torch
h = os.environ.get("ZE_FLAT_DEVICE_HIERARCHY")
print("hierarchy", h, "torch", torch.__version__, "xpu_available", torch.xpu.is_available(),
      "device_count", torch.xpu.device_count())
if torch.xpu.is_available():
    d = torch.device("xpu:0")
    p = torch.xpu.get_device_properties(0)
    print("dev0", p.name, "mem_GB", round(p.total_memory/2**30, 1))
    a = torch.randn(4096, 4096, device=d, dtype=torch.bfloat16)
    torch.xpu.synchronize(); t0 = time.perf_counter()
    for _ in range(20): a = a @ a * 0.001
    torch.xpu.synchronize()
    dt = time.perf_counter() - t0
    print("bf16 4096^2 matmul x20:", round(dt*1000, 1), "ms ->",
          round(20 * 2 * 4096**3 / dt / 1e12, 1), "TFLOP/s")
EOF
done

echo "=== xccl availability"
python -c "import torch.distributed as d; print('xccl', getattr(d,'is_xccl_available',lambda:None)())"

echo "=== bench ddp scale-1 (short)"
ZE_FLAT_DEVICE_HIERARCHY=COMPOSITE torchrun --standalone --nproc_per_node 1 \
  pvc_anchor_bench.py --mode ddp --config-id smoke_ddp_scale_1 --repeat-id smoke01 \
  --output-dir $SMOKE/ddp1 --node-count 1 --warmup-steps 1 --measured-steps 3

echo "=== bench ddp scale-2 (short, collective check)"
ZE_FLAT_DEVICE_HIERARCHY=COMPOSITE torchrun --standalone --nproc_per_node 2 \
  pvc_anchor_bench.py --mode ddp --config-id smoke_ddp_scale_2 --repeat-id smoke01 \
  --output-dir $SMOKE/ddp2 --node-count 1 --warmup-steps 1 --measured-steps 3

echo "=== bench tp scale-2 (short)"
ZE_FLAT_DEVICE_HIERARCHY=COMPOSITE torchrun --standalone --nproc_per_node 2 \
  pvc_anchor_bench.py --mode tp --config-id smoke_tp_scale_2 --repeat-id smoke01 \
  --output-dir $SMOKE/tp2 --node-count 1 --warmup-steps 1 --measured-steps 3

echo "=== bench pp scale-2 (short, failure-preserving)"
ZE_FLAT_DEVICE_HIERARCHY=COMPOSITE torchrun --standalone --nproc_per_node 2 \
  pvc_anchor_bench.py --mode pp --config-id smoke_pp_scale_2 --repeat-id smoke01 \
  --output-dir $SMOKE/pp2 --node-count 1 --pipeline-stages 2 --pipeline-microbatches 4 \
  --warmup-steps 1 --measured-steps 3 || echo "PP smoke failed (preserved)"

echo "=== SMOKE COMPLETE"
