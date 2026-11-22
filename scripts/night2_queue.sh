#!/bin/bash
# Night 2 (6 hours). Each step starts when the previous one ends. No network needed. Steps that fail are logged and the queue moves on.
#  1. Dedicated 6r50 model, same recipe and seed as the shared model  -> fair shared-vs-dedicated comparison on the schedule we use
#  2. Second backbone seed of the shared model                          -> is the result one lucky backbone?
#  3. Measured ablation: B0 / merge only / exits only / both            -> merging's added value, measured instead of predicted
#  4. Selection on all models, test reported after designs are fixed   -> certified_v2/
#  5. Figures
#  6. Third shared seed only if the time left allows it, then selection again -> certified_v3/
cd "/home/stavan-khobare/Desktop/AIML Shi" || exit 1
PY=.venv/bin/python; Q=outputs/results/night2_queue.log; END=$(date -d "+6 hours" +%s)
say(){ echo "$(date '+%H:%M:%S') $*" >> "$Q"; }
run(){ local name=$1; shift; say "$name start"; if "$@" >> "outputs/results/night2_${name}.log" 2>&1; then say "$name done"; else say "$name FAILED (see night2_${name}.log)"; fi; }
say "queue started, hard end $(date -d @$END '+%H:%M')"
T0=$(date +%s)
run train_d6r50   env GV_TAG=d6r50 GV_SEED=0 GV_SCHEDS=6r50 $PY scripts/shared_backbone.py
run extract_d6r50 env GV_MODELS="d6r50:6r50" $PY scripts/extract_heads.py
T1=$(date +%s)
run train_s1      env GV_TAG=shared_s1 GV_SEED=1 $PY scripts/shared_backbone.py
run extract_s1    env GV_MODELS="shared_s1:all" $PY scripts/extract_heads.py
SEED_SECS=$(( $(date +%s) - T1 ))
run energy_ablation $PY scripts/real_energy.py --out ablation --minutes 75 --designs "6r50 g8@0.05 L10@0.12|none g6@0.05 L8@0.12|6r50|6r50 g6@0.03 L8@0.05"
run select_v2     env GV_CERT_OUT=certified_v2 GV_FAMILIES=shared,shared_nomerge,b0,d6r50,shared_6r50,shared_s1,shared_s1_nomerge $PY scripts/certified_selection.py --report-test --repeats 50
run figures       $PY scripts/make_figures.py
LEFT=$(( END - $(date +%s) ))
say "one shared seed took ${SEED_SECS}s, ${LEFT}s left"
if [ $(( SEED_SECS + 3600 )) -lt $LEFT ]; then
  run train_s2    env GV_TAG=shared_s2 GV_SEED=2 $PY scripts/shared_backbone.py
  run extract_s2  env GV_MODELS="shared_s2:all" $PY scripts/extract_heads.py
  run select_v3   env GV_CERT_OUT=certified_v3 GV_FAMILIES=shared,shared_nomerge,shared_s1,shared_s1_nomerge,shared_s2,shared_s2_nomerge $PY scripts/certified_selection.py --report-test --repeats 50
  run figures2    $PY scripts/make_figures.py
else
  say "not enough time for a third seed, skipped"
fi
say "QUEUE FINISHED after $(( ($(date +%s) - T0) / 60 )) min"
