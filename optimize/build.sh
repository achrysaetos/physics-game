#!/usr/bin/env bash
# Builds optimize/dwopt: the game core (core/deadweight.cc, compiled into the same translation unit)
# plus the offline get-up optimizer, against a native MuJoCo built from the pinned source.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
MUJOCO_SRC=$(cd "${MUJOCO_SRC:-$root/../mujoco-physics}" && pwd)
MUJOCO_NATIVE=${MUJOCO_NATIVE:-$root/.build/mujoco-native}
if [[ ! -f "$MUJOCO_NATIVE/lib/libmujoco.so" ]]; then
  cmake -S "$MUJOCO_SRC" -B "$MUJOCO_NATIVE" -DCMAKE_BUILD_TYPE=Release -DMUJOCO_BUILD_EXAMPLES=OFF \
    -DMUJOCO_BUILD_TESTS=OFF -DMUJOCO_BUILD_SIMULATE=OFF
  cmake --build "$MUJOCO_NATIVE" --target mujoco -j"$(nproc)"
fi
g++ -std=c++17 -O2 ${DWFLAGS:-} -pthread -I"$root/train/native" -I"$MUJOCO_SRC/include" -I"$root/core" \
  "$root/optimize/dwopt.cc" -o "$root/optimize/dwopt" \
  -L"$MUJOCO_NATIVE/lib" -lmujoco -Wl,-rpath,"$MUJOCO_NATIVE/lib"
