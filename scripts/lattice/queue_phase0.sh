#!/bin/bash
# Phase 0 GPU queue: one GPU job at a time. Logs in outputs/results/lattice/.
cd "$(dirname "$0")/../.."; PY=.venv/bin/python; L=outputs/results/lattice
echo "$(date +%T) queue start" >> $L/queue.log
$PY scripts/lattice/extract.py nette woof >> $L/extract.out 2>&1 || { echo "$(date +%T) extract FAILED" >> $L/queue.log; exit 1; }
echo "$(date +%T) extract done" >> $L/queue.log
$PY scripts/lattice/probes.py nette woof >> $L/probes.out 2>&1 || { echo "$(date +%T) probes FAILED" >> $L/queue.log; exit 1; }
echo "$(date +%T) probes done" >> $L/queue.log
$PY scripts/lattice/costs.py >> $L/costs.out 2>&1 || { echo "$(date +%T) costs FAILED" >> $L/queue.log; exit 1; }
echo "$(date +%T) costs done" >> $L/queue.log
