#!/usr/bin/env bash
set -euo pipefail
out=${1:?Dossier de construction attendu}
here=$(cd -- "$(dirname -- "$0")" && pwd)
mkdir -p "$out"
cxx=${CXX:-c++}
compile=(-std=c++23 -O2 -Wall -Wextra -Werror -Wno-missing-field-initializers)
if [[ -n ${KIRARI_DEPS_PREFIX:-} ]]; then compile+=("-I$KIRARI_DEPS_PREFIX/include"); fi
"$cxx" "${compile[@]}" "$here/c64.cpp" "$here/pipeline_stats.cpp" $(pkg-config --cflags --libs vulkan) -o "$out/c64"
for n in 8 16; do
  glslangValidator --target-env vulkan1.2 -V -DCOOPERATIVE -DTILE_N="$n" "$here/c64.comp" -o "$out/c64-$n.spv"
done
glslangValidator --target-env vulkan1.2 -V "$here/c64.comp" -o "$out/c64-generic.spv"
