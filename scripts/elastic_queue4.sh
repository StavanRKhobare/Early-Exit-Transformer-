#!/bin/bash
# After QUEUE3 was stopped by hand: wait for elastic seed 0 training, then extract (no 192 px, to save time).
cd "$(dirname "$0")/.."; L=outputs/results/elastic
until grep -q DONE $L/models/elastic/progress.log; do sleep 20; done; sleep 5
GV_MODELS="elastic:64,96,128,160,224" .venv/bin/python scripts/extract_elastic.py > $L/extract_elastic.log 2>&1; echo "$(date +%T) extract elastic rc=$?" >> $L/queue.log
