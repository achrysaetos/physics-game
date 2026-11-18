#!/usr/bin/env bash
# Builds train/learned/deadweight.cc as a native shared library (train/native/libdeadweight.so) against a
# native MuJoCo built from the same pinned source as the wasm, so training steps the game's own code.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
MUJOCO_SRC=$(cd "${MUJOCO_SRC:-$root/../mujoco-physics}" && pwd)
MUJOCO_NATIVE=${MUJOCO_NATIVE:-$root/.build/mujoco-native}
if [[ ! -f "$MUJOCO_NATIVE/lib/libmujoco.so" ]]; then
  cmake -S "$MUJOCO_SRC" -B "$MUJOCO_NATIVE" -DCMAKE_BUILD_TYPE=Release -DMUJOCO_BUILD_EXAMPLES=OFF \
    -DMUJOCO_BUILD_TESTS=OFF -DMUJOCO_BUILD_SIMULATE=OFF
  cmake --build "$MUJOCO_NATIVE" --target mujoco -j"$(nproc)"
fi
g++ -std=c++17 -O2 -shared -fPIC -fvisibility=hidden -I"$root/train/native" -I"$MUJOCO_SRC/include" \
  "$root/train/learned/deadweight.cc" -o "$root/train/native/libdeadweight.so.tmp" \
  -L"$MUJOCO_NATIVE/lib" -lmujoco -Wl,-rpath,"$MUJOCO_NATIVE/lib"
# Rename rather than overwrite: running trainers keep their mapped copy.
mv "$root/train/native/libdeadweight.so.tmp" "$root/train/native/libdeadweight.so"
