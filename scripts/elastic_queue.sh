#!/bin/bash
# Night 3 queue (2026-11-14): elastic-resolution backbones and static-resolution baselines. Accuracy only, no energy.
cd "$(dirname "$0")/.."; PY=.venv/bin/python; L=outputs/results/elastic
run(){ echo "$(date +%T) start $1" >> $L/queue.log; env $2 $PY scripts/elastic_backbone.py > $L/train_$1.log 2>&1; echo "$(date +%T) end $1 rc=$?" >> $L/queue.log; }
run elastic   "GV_TAG=elastic GV_SEED=0"
run r160      "GV_TAG=r160 GV_RES=160"
run r128      "GV_TAG=r128 GV_RES=128"
run elastic_s1 "GV_TAG=elastic_s1 GV_SEED=1"
run elastic_nokd "GV_TAG=elastic_nokd GV_KD=0"
run elastic_s2 "GV_TAG=elastic_s2 GV_SEED=2"
echo "$(date +%T) QUEUE DONE" >> $L/queue.log
