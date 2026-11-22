#!/usr/bin/env bash
# Step 3 (clean cost table). Run only with other apps closed and RAPL readable:
#   sudo chmod a+r /sys/class/powercap/intel-rapl:0/energy_uj
# 1) energy of the Flowers fine-tuning recipe: 60 s idle draw + one training epoch (GPU NVML + CPU-package RAPL), start <= 70 C
# 2) GPU fp32 cost table at 224 px, strict 70 C start rule   3) CPU fp32 cost table at 224 px (RAPL), 60 C start rule
# Run detached: setsid nohup bash scripts/lattice/step3_queue.sh > /dev/null 2>&1 < /dev/null &
cd "$(dirname "$0")/../.." || exit 1
OUT=outputs/results/lattice/step3_queue.out
{
  date; nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw --format=csv,noheader
  cat /sys/class/powercap/intel-rapl:0/energy_uj > /dev/null || { echo "RAPL not readable"; echo STEP3_FAILED; exit 1; }
  .venv/bin/python scripts/lattice/finetune.py flowers --energy && \
  .venv/bin/python scripts/lattice/costs2.py --dev gpu --res 224 --strict && \
  .venv/bin/python scripts/lattice/costs2.py --dev cpu --res 224 && echo STEP3_OK || echo STEP3_FAILED
  date
} >> "$OUT" 2>&1
