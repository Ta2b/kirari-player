#!/usr/bin/env bash
# Construction C++ MNN upstream sans GPU, sous tmpfs privé et limite de volume.
set -euo pipefail
scratch="$(realpath "${1:?scratch tmpfs dédié}")"
cap="${2:-512}"
case "$scratch" in /dev/shm/kirari-mnn-source.*) ;; *) echo "scratch inattendu" >&2; exit 2;; esac
case "$cap" in 512|1024) ;; *) echo "budget autorisé: 512 ou 1024 Mio" >&2; exit 2;; esac
test "$(findmnt -n -o FSTYPE --target "$scratch")" = tmpfs
test "$(git -C "$scratch/src" rev-parse HEAD)" = 7e3c6fb5225d3ccf22807ee641332669df34650d
git -C "$scratch/src" diff --quiet
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
build="$scratch/build"
mkdir -p "$scratch/work-tmp"
export TMPDIR="$scratch/work-tmp"
limit_bytes=$((cap * 1024 * 1024))
if test ! -f "$build/build.ninja"; then
  cmake -S "$scratch/src" -B "$build" -G Ninja \
    -DCMAKE_BUILD_TYPE=MinSizeRel -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DCMAKE_CXX_EXTENSIONS:BOOL=OFF \
    -DMNN_BUILD_CONVERTER=ON -DMNN_BUILD_TOOLS=OFF -DMNN_BUILD_TEST=OFF \
    -DMNN_BUILD_BENCHMARK=OFF -DMNN_BUILD_DEMO=OFF -DMNN_BUILD_TRAIN=OFF \
    -DMNN_USE_SSE=OFF -DMNN_BUILD_PROTOBUFFER=ON -DMNN_BUILD_TORCH=OFF \
    -DMNN_BUILD_SHARED_LIBS=ON -DMNN_SEP_BUILD=OFF -DMNN_VULKAN=ON \
    -DMNN_OPENCL=OFF -DMNN_OPENGL=OFF -DMNN_CUDA=OFF -DMNN_TENSORRT=OFF \
    -DMNN_BUILD_LLM=OFF '-DCMAKE_SHARED_LINKER_FLAGS=-Wl,--warn-execstack,--error-execstack' \
    '-DCMAKE_EXE_LINKER_FLAGS=-Wl,--warn-execstack,--error-execstack'
fi
for option in MNN_VULKAN:BOOL=ON MNN_USE_SSE:BOOL=OFF MNN_CUDA:BOOL=OFF MNN_BUILD_CONVERTER:BOOL=ON; do
  grep -Fx "$option" "$build/CMakeCache.txt" >/dev/null || { echo "option CMake inattendue: $option" >&2; exit 2; }
done
usage_bytes() { du -s -B1 "$scratch" | cut -f1; }
peak="$(usage_bytes)"
test "$peak" -lt "$limit_bytes"
log="$here/logs/mnn-source.build-${cap}mib.log"
setsid cmake --build "$build" --target MNNConvert --parallel 1 > "$log" 2>&1 &
pid=$!
watchdog() {
  if kill -0 "$pid" 2>/dev/null; then kill -- -"$pid" 2>/dev/null || kill "$pid" 2>/dev/null || :; fi
}
trap watchdog EXIT INT TERM
while kill -0 "$pid" 2>/dev/null; do
  size="$(usage_bytes)"
  if (( size > peak )); then peak="$size"; fi
  if (( size > limit_bytes )); then
    printf 'CAP %s Mio dépassé (%s octets), arrêt groupe %s\n' "$cap" "$size" "$pid" >&2
    watchdog
    wait "$pid" || :
    exit 75
  fi
  sleep 2
done
rc=0
wait "$pid" || rc=$?
trap - EXIT INT TERM
final_size="$(usage_bytes)"
if (( final_size > peak )); then peak="$final_size"; fi
printf 'build rc=%d, scratch=%s octets, pic échantillonné=%s octets\n' "$rc" "$final_size" "$peak"
tail -12 "$log"
test "$rc" = 0
# Ne lancer aucun binaire si une bibliothèque demande encore une pile exécutable.
while IFS= read -r -d '' elf; do
  stack="$(readelf -W -l "$elf" | awk '/GNU_STACK/{print $7}')"
  printf '%s stack=%s\n' "$elf" "$stack"
  test "$stack" = RW || { echo "MNN non sûr: pile différente de RW" >&2; exit 2; }
done < <(find "$build" -type f \( -name 'MNNConvert' -o -name '*.so*' \) -print0)
