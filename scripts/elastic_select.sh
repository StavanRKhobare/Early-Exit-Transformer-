#!/bin/bash
# Wait for elastic probabilities, then cascade selection with the test report (rule fixed beforehand).
cd "$(dirname "$0")/.."; L=outputs/results/elastic
until [ -f $L/probs_elastic.npz ]; do sleep 20; done; sleep 10
GV_MODEL=elastic GV_OUT=selection_elastic GV_STATIC= .venv/bin/python scripts/cascade_selection.py --repeats 10 --report-test > $L/selection_elastic.log 2>&1
echo "$(date +%T) selection elastic rc=$?" >> $L/queue.log
