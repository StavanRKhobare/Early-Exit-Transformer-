#!/usr/bin/env bash
# Fine-tune -> fine-tuned features -> exit probes -> cal analysis, for one dataset. Run detached (setsid nohup).
# Usage: bash scripts/lattice/ft_chain.sh flowers
set -o pipefail; ds=$1; cd "$(dirname "$0")/../.."
cool() { until [ "$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader)" -lt 75 ]; do sleep 5; done; }
{ .venv/bin/python scripts/lattice/finetune.py $ds --epochs 10 && cool && .venv/bin/python scripts/lattice/extract2.py $ds --ft --lens \
  && .venv/bin/python scripts/lattice/probes2.py $ds --ft && .venv/bin/python scripts/lattice/steps23.py $ds --ft \
  && LATTICE_COSTS=gpu .venv/bin/python scripts/lattice/ft_quick.py $ds && LATTICE_COSTS=cpu .venv/bin/python scripts/lattice/ft_quick.py $ds && echo CHAIN_OK || echo CHAIN_FAILED; } 2>&1 \
  | grep -v -i warn > outputs/results/lattice/ft_${ds}_chain.out
