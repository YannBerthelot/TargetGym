#!/usr/bin/env bash
# Probe only: reprice, then tg.score's headline for each pair.  room.sh  (in replan_tree)
set -e
A=$HOME/scratch/2026-11-28-v1-wind/out/anem
PY=~/scratch/2026-11-26-record-five/wt_dry/.venv3.13/bin/python
# The stored cost must equal its terms' sum before repricing.
$PY -c "
import json,glob
bad=[f for f in glob.glob('$A/*/*.json') if abs(sum(json.load(open(f))['terms'][k] for k in ('lost','tower','pitch','failure'))-json.load(open(f))['cost'])>1e-12*max(1,json.load(open(f))['cost'])]
print('cost != sum of terms:', len(bad), bad[:3])
import collections; print('trips', collections.Counter((f.split('/')[-2], json.load(open(f))['trips']) for f in glob.glob('$A/*/*.json')))"
ln -sfn ../obsP120 $A/obsP120 2>/dev/null || true
$PY ../room_reprice.py $A
for c in lo hi; do for d in 75 86 118; do
  echo "=== replan_lo vs s1 at $c d$d"
  JAX_PLATFORMS=cpu PYTHONPATH=$PWD/src $PY ../probe/combine.py $A/rp replan_lo@${c}d$d s1@${c}d$d
done; done
for c in lo hi; do
  echo "=== obsP120 vs s1 at $c d86"
  JAX_PLATFORMS=cpu PYTHONPATH=$PWD/src $PY ../probe/combine.py $A/rp obsP120@${c}d86 s1@${c}d86
done
