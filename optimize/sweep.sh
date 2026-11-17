#!/usr/bin/env bash
# Runs `dwopt plan` once per setting line (env assignments) from one start, two at a time, and
# prints whether each stood. Each run writes its trajectory under <out>/<n>/; finished runs are
# skipped, so a restarted sweep resumes.
# usage: optimize/sweep.sh <starts> <index> <out dir> <settings file>
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
starts=$1 idx=$2 out=$3 settings=$4
mkdir -p "$out"
n=0
while read -r line; do
  [[ -z "$line" || "$line" == \#* ]] && continue
  n=$((n + 1))
  dir="$out/$n"
  if [[ -f "$dir.log" ]] && grep -q wall "$dir.log"; then continue; fi
  mkdir -p "$dir"
  (env $line DW_ILQR=1 DW_PHASED=1 DW_THREADS=2 DW_ROOT="$root" stdbuf -oL "$root/optimize/dwopt" plan "$starts" "$dir" "$idx" 1 > "$dir.log" 2>&1) &
  if (( n % 2 == 0 )); then wait; fi
done < "$settings"
wait
for f in "$out"/*.log; do echo "$(basename "$f" .log) | $(sed -n "$(basename "$f" .log)p" <(grep -v '^#' "$settings" | grep -v '^$')) | $(grep wall "$f")"; done
