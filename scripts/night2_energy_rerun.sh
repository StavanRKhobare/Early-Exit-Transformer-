#!/bin/bash
# Re-runs the measured ablation after the night-2 queue ends. The first attempt (23:51) was stopped: apps were open and CPU energy (RAPL) was not readable.
cd "/home/stavan-khobare/Desktop/AIML Shi" || exit 1
Q=outputs/results/night2_queue.log; say(){ echo "$(date '+%H:%M:%S') $*" >> "$Q"; }
until grep -q "QUEUE FINISHED" "$Q"; do sleep 30; done
say "energy_rerun start (RAPL readable: $( [ -r /sys/class/powercap/intel-rapl:0/energy_uj ] && echo yes || echo no))"
if .venv/bin/python scripts/real_energy.py --out ablation --minutes 75 --designs "6r50 g8@0.05 L10@0.12|none g6@0.05 L8@0.12|6r50|6r50 g6@0.03 L8@0.05" >> outputs/results/night2_energy_rerun.log 2>&1; then say "energy_rerun done"; else say "energy_rerun FAILED"; fi
.venv/bin/python scripts/make_figures.py >> outputs/results/night2_figures3.log 2>&1 && say "figures3 done"
say "ALL DONE"
