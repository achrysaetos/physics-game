#!/usr/bin/env bash
# Rebuilds wasm/deadweight.{mjs,wasm} against MuJoCo static libs built from the pinned commit.
set -euo pipefail

MUJOCO_COMMIT=d80963ee85c2279737c2c1986e729211bc24bfba
root=$(cd "$(dirname "$0")/.." && pwd)
MUJOCO_SRC=$(cd "${MUJOCO_SRC:-$root/../mujoco-physics}" && pwd)
MUJOCO_BUILD=${MUJOCO_BUILD:-$root/.build/mujoco-wasm}
MUJOCO_LIB=$MUJOCO_BUILD/lib
EMSDK=$(cd "${EMSDK:-$root/../emsdk}" && pwd)
actual=$(git -C "$MUJOCO_SRC" rev-parse HEAD)
if [[ "$actual" != "$MUJOCO_COMMIT" ]]; then
  echo "MuJoCo at $MUJOCO_SRC is $actual, expected $MUJOCO_COMMIT" >&2
  exit 1
fi

# shellcheck disable=SC1091
source "$EMSDK/emsdk_env.sh" >/dev/null 2>&1

if [[ ! -f "$MUJOCO_LIB/libmujoco.a" ]]; then
  flags="-O3 -msimd128 -flto -DNDEBUG"
  emcmake cmake -S "$MUJOCO_SRC" -B "$MUJOCO_BUILD" -DCMAKE_BUILD_TYPE=Release \
    -DMUJOCO_WASM_THREADS=OFF -DMUJOCO_BUILD_TESTS_WASM=OFF \
    -DCMAKE_C_FLAGS="$flags" -DCMAKE_CXX_FLAGS="$flags"
  cmake --build "$MUJOCO_BUILD" --target mujoco -j"$(nproc)"
fi

exports=$(grep -oE 'dw_[a-z_]*\(' "$root/core/deadweight.cc" | sort -u | sed 's/(//; s/^/_/' | paste -sd, -)

obj=$(mktemp -d)/deadweight.o
em++ -c "$root/core/deadweight.cc" -o "$obj" \
  -std=c++17 -O3 -msimd128 -flto -DNDEBUG -fno-exceptions -Wall -I"$MUJOCO_SRC/include"

# MuJoCo itself is built with exception support, so only the core object drops it.
em++ "$obj" -o "$root/wasm/deadweight.mjs" -O3 -msimd128 -flto \
  -L"$MUJOCO_LIB" -lmujoco -lccd -ltinyxml2 -lqhullstatic_r -ltinyobjloader -lminiz \
  -sMODULARIZE=1 -sEXPORT_ES6=1 -sENVIRONMENT=web,worker,node \
  -sALLOW_MEMORY_GROWTH=1 -sINITIAL_MEMORY=64MB -sSTACK_SIZE=1MB \
  -sEXPORTED_FUNCTIONS="$exports,_malloc,_free" \
  -sEXPORTED_RUNTIME_METHODS=HEAPF32,HEAPF64,stringToNewUTF8,UTF8ToString

ls -l "$root/wasm"
