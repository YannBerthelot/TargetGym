#!/usr/bin/env bash
# Probe only: raise a running batch's lanes as memory frees.
#   widen.sh PATTERN TARGET
# Each minute: if the batch's xargs (pgrep -f PATTERN) runs under TARGET lanes,
# bob has over 60 GB available and this account holds under 215 GB, add a lane
# (GNU xargs: SIGUSR1). Stops when the batch ends.
pat=$1 target=$2 lanes=1
while xp=$(pgrep -u "$USER" -f "xargs -P .*$pat" | head -1) && [ -n "$xp" ]; do
  avail=$(free -g | awk '/^Mem:/ {print $7}')
  mine=$(ps -u "$USER" -o rss= | awk '{s+=$1} END {printf "%d", s/1e6}')
  if [ "$lanes" -lt "$target" ] && [ "$avail" -gt 60 ] && [ "$mine" -lt 215 ]; then
    kill -USR1 "$xp" && lanes=$((lanes + 1)) && echo "$(date +%H:%M) lanes $lanes (avail $avail, mine $mine)"
    sleep 600  # let the new lane reach its working size before the next check
  fi
  sleep 60
done
echo WIDEN_DONE
