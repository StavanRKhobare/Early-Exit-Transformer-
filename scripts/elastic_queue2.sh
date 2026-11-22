#!/bin/bash
# Rerun after the in-place prep bug (2026-11-14 07:40). Baseline extraction first, then elastic seed 0, then its extraction, then seed 1.
cd "$(dirname "$0")/.."; PY=.venv/bin/python; L=outputs/results/elastic
note(){ echo "$(date +%T) $1" >> $L/queue.log; }
note "QUEUE2 start"
GV_MODELS="b0:224;r160:160;r128:128" $PY scripts/extract_elastic.py > $L/extract_baselines.log 2>&1; note "extract baselines rc=$?"
GV_TAG=elastic GV_SEED=0 $PY scripts/elastic_backbone.py > $L/train_elastic.log 2>&1; note "train elastic rc=$?"
GV_MODELS="elastic:64,96,128,160,192,224" $PY scripts/extract_elastic.py > $L/extract_elastic.log 2>&1; note "extract elastic rc=$?"
GV_TAG=elastic_s1 GV_SEED=1 $PY scripts/elastic_backbone.py > $L/train_elastic_s1.log 2>&1; note "train elastic_s1 rc=$?"
GV_MODELS="elastic_s1:64,96,128,160,192,224" $PY scripts/extract_elastic.py > $L/extract_elastic_s1.log 2>&1; note "extract elastic_s1 rc=$?"
note "QUEUE2 DONE"
