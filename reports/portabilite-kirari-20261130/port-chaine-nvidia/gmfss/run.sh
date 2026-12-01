#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 4 ]]; then
  printf 'Usage : bash %s SOURCE_RC11 SORTIE ICD_LAVAPIPE INCLUDE_VULKAN\n' "$0" >&2
  exit 2
fi

here=$(cd -- "$(dirname -- "$0")" && pwd)
source_dir=$1
out=$2
icd=$3
vulkan_include=$4
mkdir -p -- "$out"
test -r "$icd"

for part in accumulate normalize; do
  glslc --target-env=vulkan1.2 -O -Werror "$here/gmfss_splat_$part.comp" -o "$out/$part.spv"
  spirv-val --target-env vulkan1.2 "$out/$part.spv"
  spirv-dis "$out/$part.spv" -o "$out/$part.spvasm"
done

c++ -std=c++23 -O2 -Wall -Wextra -Wpedantic -Werror -ffp-contract=off \
  -isystem "$vulkan_include" -I "$source_dir/src" "$here/probe.cpp" \
  "$source_dir/src/kernels/ref/gmfss.cpp" "$source_dir/src/kernels/ref/warp.cpp" \
  "$source_dir/src/kernels/ref/warp_pan.cpp" -lvulkan -o "$out/probe"

env -u VK_ICD_FILENAMES -u VK_ADD_DRIVER_FILES -u VK_LOADER_DRIVERS_SELECT -u VK_LOADER_DRIVERS_DISABLE \
  VK_DRIVER_FILES="$icd" VK_LOADER_LAYERS_DISABLE='~implicit~' \
  "$out/probe" "$out/accumulate.spv" "$out/normalize.spv" 2>&1 | tee "$out/run.log"

if rg -q 'Validation Error|ERROR / SPEC|SYNC-HAZARD' "$out/run.log"; then
  exit 1
fi
