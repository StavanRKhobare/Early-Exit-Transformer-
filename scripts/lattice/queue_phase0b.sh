#!/bin/bash
# Phase 0, part 2: measured cost table (resumes from the CSV), then the decision analysis and the report.
cd "$(dirname "$0")/../.."; PY=.venv/bin/python; L=outputs/results/lattice
echo "$(date +%T) queue b start" >> $L/queue.log
$PY scripts/lattice/costs.py >> $L/costs.out 2>&1 || { echo "$(date +%T) costs FAILED" >> $L/queue.log; exit 1; }
echo "$(date +%T) costs done" >> $L/queue.log
$PY scripts/lattice/phase0.py woof nette >> $L/phase0.out 2>&1 || { echo "$(date +%T) phase0 FAILED" >> $L/queue.log; exit 1; }
echo "$(date +%T) phase0 done" >> $L/queue.log
$PY scripts/lattice/phase0_report.py >> $L/phase0.out 2>&1 || { echo "$(date +%T) report FAILED" >> $L/queue.log; exit 1; }
echo "$(date +%T) report done" >> $L/queue.log
