#!/usr/bin/env bash
# CIFAR-100 fine-tuning check: 10k-image class-stratified subset of probe_train, same recipe as Flowers/DTD; features for
# cal + holdout only (compressed); cal-only primary comparison (ft_quick). Run detached (setsid nohup).
set -o pipefail; ds=cifar100; cd "$(dirname "$0")/../.."
cool() { until [ "$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader)" -lt 75 ]; do sleep 5; done; }
{ .venv/bin/python scripts/lattice/finetune.py $ds --epochs 10 --subset 10000 && cool && .venv/bin/python scripts/lattice/extract2.py $ds --ft --lens --evalonly \
  && LATTICE_COSTS=gpu .venv/bin/python scripts/lattice/ft_quick.py $ds && LATTICE_COSTS=cpu .venv/bin/python scripts/lattice/ft_quick.py $ds && echo CHAIN_OK || echo CHAIN_FAILED; } 2>&1 \
  | grep -v -i warn > outputs/results/lattice/ft_${ds}_chain.out
