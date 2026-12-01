#!/usr/bin/env bash
# Rejoue la compilation des deux objets de test concernés et la liaison Ninja du test CPU.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
upgrade="$root/build/chantier-nvidia/upgrade-11.5-20261130"
stock="$upgrade/build"
out="$upgrade/crd-targeted-tests"
cache="$stock/CMakeCache.txt"
ninja=$(sed -n 's/^CMAKE_MAKE_PROGRAM:[^=]*=//p' "$cache")
prefix=tests/unit/gpu/CMakeFiles/kirari_gpu_tests.dir
binary=tests/unit/gpu/kirari_gpu_tests
[[ $# == 0 && -x "$ninja" && ! -e "$out" && ! -L "$out" ]]
bash "$root/reports/nvidia-stack-upgrade-20261130/config-build-crd.sh" --plan >/dev/null
mkdir "$out"
export TMPDIR="$out"
export KIRARI_AB_RIFE_D1_CRD=0

names=(rife_native_verdict_test guarded_relay_test)
for stem in "${names[@]}"; do
  obj="$prefix/$stem.cpp.o"
  raw=$("$ninja" -C "$stock" -t commands -s "$obj")
  [[ $raw == '/usr/bin/c++ '* && $raw != *$'\n'* && $raw == *' -O3 -DNDEBUG '* ]]
  command=${raw//"$obj"/"$out/$stem.cpp.o"}
  command=${command//"$upgrade/src"/"$upgrade/crd-src"}
  command=${command//"$stock"/"$out"}
  printf '%s\n' "$command" > "$out/$stem.cmd"
  (cd "$out"; bash -c "$command") 2>&1 | tee "$out/$stem.log"
done

raw=$("$ninja" -C "$stock" -t commands -s "$binary")
[[ $raw == ': && /usr/bin/c++ '* && $raw != *$'\n'* && $raw == *' -O3 -DNDEBUG '* ]]
command=${raw//"$prefix/link.d"/"$out/link.d"}
command=${command//"$binary"/"$out/kirari_gpu_tests"}
for stem in "${names[@]}"; do
  command=${command//"$prefix/$stem.cpp.o"/"$out/$stem.cpp.o"}
done
printf '%s\n' "$command" > "$out/link.cmd"
(cd "$stock"; bash -c "$command") 2>&1 | tee "$out/link.log"
sha256sum "$stock/$binary" "$out/"*.o "$out/kirari_gpu_tests" | tee "$out/test.sha256"
"$out/kirari_gpu_tests" '*D1 CRD*' 2>&1 | tee "$out/crd-tests.log"
"$out/kirari_gpu_tests" 2>&1 | tee "$out/all-tests.log"
