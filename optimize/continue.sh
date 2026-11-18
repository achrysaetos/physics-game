#!/usr/bin/env bash
# Continuation in muscle strength: plans at full strength, then re-plans at each weaker blend
# DW_LAMBDA (0 full strength, 1 the start's own damaged muscles), each guided by the previous
# solution. Stops at the first blend that does not stand. Finished blends are kept and skipped.
# usage: optimize/continue.sh <starts> <index> <out dir> [lambdas...]  (extra env passes through)
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
starts=$1 idx=$2 out=$3
shift 3
lambdas=${*:-0 0.2 0.4 0.6 0.8 1}
mkdir -p "$out"
guide=""
for l in $lambdas; do
  dir="$out/l$l"
  mkdir -p "$dir"
  if ! grep -q wall "$dir.log" 2>/dev/null; then
    env DW_LAMBDA=$l ${guide:+DW_GUIDE=$guide} DW_ILQR=1 DW_PHASED=1 DW_ROOT="$root" stdbuf -oL "$root/optimize/dwopt" plan "$starts" "$dir" "$idx" 1 > "$dir.log" 2>&1
  fi
  echo "lambda $l: $(grep wall "$dir.log")"
  grep -q "stood at" "$dir.log" || break
  guide=$(ls "$dir"/*.traj)
done
