#!/bin/sh
# All steps of run.py for experiments 5, 3 and 4, about eight minutes on four cores. Set PY to the Python 3.8 interpreter.
set -e
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1
for e in diff-adv sim-adv; do
  $PY run.py keys $e
  for c in 1 2; do $PY run.py similar $e $c > "$FASTZIP_OUT/similar_${e}_$c.txt" & done; wait
  $PY run.py pair $e gyrW & $PY run.py pair $e bar & $PY run.py follow $e & wait
  $PY run.py pair $e acc_v & $PY run.py pair $e acc_h & wait
done
$PY run.py keys diff-park     # experiment 4, only for the following car
$PY run.py follow diff-park
