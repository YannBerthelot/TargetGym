#!/usr/bin/env bash
# Probe only: run episode.py once per (scenario, seed), at most $1 at a time.
#   batch.sh PAR LINE OUT SEEDS [key=value ...]
# from ~/scratch/2026-11-28-v1-wind/code
par=$1 line=$2 out=$3 seeds=$4; shift 4
extra="$*"
PY=${PY:-~/scratch/2026-11-26-record-five/wt_dry/.venv3.13/bin/python}
a=${seeds%-*} b=${seeds#*-}
# WAIT_FOR: pids to wait on first. JOBS: "scenario seed" pairs, ';'-separated,
# in place of SCENARIOS x SEEDS.
for p in ${WAIT_FOR:-}; do while kill -0 "$p" 2>/dev/null; do sleep 30; done; done
if [ -n "${JOBS:-}" ]; then echo "$JOBS" | tr ';' '\n'; else
for s in ${SCENARIOS:-normal near_rated gusty_class_a near_cut_out curtailment extreme_gust}; do
  for k in $(seq $a $b); do echo "$s $k"; done
done; fi | xargs -P "$par" -L 1 bash -c 'JAX_PLATFORMS=cpu PYTHONPATH=$PWD/src:../probe '"$PY"' ../probe/episode.py '"$line"' $0 $1 '"$out"' '"$extra"' > '"$out"'.$0.$1.log 2>&1 || echo "FAILED $0 $1"'
echo BATCH_DONE
