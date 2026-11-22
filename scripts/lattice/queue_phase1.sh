#!/bin/bash
# Phase 1 measurement queue, one job at a time: GPU cost table -> CPU cost table -> Phase 1 analysis (reads holdout once).
# Run with other applications closed. CPU table needs: sudo chmod a+r /sys/class/powercap/intel-rapl:0/energy_uj
# Start detached so it survives closing the terminal:  setsid nohup bash scripts/lattice/queue_phase1.sh >/dev/null 2>&1 &
cd "$(dirname "$0")/../.." || exit 1
O=outputs/results/lattice; L=$O/queue_phase1.log; PY=.venv/bin/python
log() { echo "$(date '+%F %T') $*" >> "$L"; }
log "queue start"
$PY scripts/lattice/costs2.py --dev gpu >> $O/costs2_gpu.out 2>&1 && log "gpu costs ok" || { log "gpu costs FAILED"; exit 1; }
$PY scripts/lattice/costs2.py --dev cpu >> $O/costs2_cpu.out 2>&1 && log "cpu costs ok" || { log "cpu costs FAILED"; exit 1; }
$PY scripts/lattice/phase1.py woof flowers >> $O/phase1.out 2>&1 && log "phase1 ok" || { log "phase1 FAILED"; exit 1; }
log "QUEUE DONE"
