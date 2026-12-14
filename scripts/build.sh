#!/usr/bin/env bash
# Configure + build the project under a memory cap. Usage: scripts/build.sh [extra cmake --build args]
# Environment: JM_JOBS (default 6; use fewer for CUDA/nvcc code), JM_MEMCAP (default 10G),
#              JM_BUILD_DIR (default build; parallel agents use their own, e.g. build-02).
# A global lock serialises builds, so only one heavy build runs at a time (RAM safety).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
JOBS="${JM_JOBS:-6}"
CAP="${JM_MEMCAP:-10G}"
BDIR="$ROOT/${JM_BUILD_DIR:-build}"
mkdir -p "$ROOT/build"
exec 9>"$ROOT/build/.build.lock"
flock 9
systemd-run --user --scope -q -p "MemoryMax=$CAP" -- bash -c "
  cmake -S '$ROOT' -B '$BDIR' -G Ninja -DCMAKE_BUILD_TYPE=Release &&
  cmake --build '$BDIR' -j$JOBS $*"
