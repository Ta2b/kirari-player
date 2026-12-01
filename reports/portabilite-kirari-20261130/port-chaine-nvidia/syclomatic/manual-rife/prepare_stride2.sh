#!/usr/bin/env bash
# Prépare les variantes pas 2, sans énumérer de GPU.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$root/../../../../.." && pwd)
clspv="$repo/build/chantier-nvidia/portable-toolchains-v1/clspv-ce-20261124/clspv-main-20261124/bin/clspv"
onnx_python=${KIRARI_ONNX_PYTHON:-/home/ta2b/.local/share/kirari-nvidia-tools/venv/bin/python}
vulkan_headers=${KIRARI_VULKAN_HEADERS:-/home/ta2b/Documents/AnimeJaNai-AutoHDR/vulkan-headers/include}
llvm=/usr/lib/llvm20/bin
"$llvm/llvm-dis" "$root/rife-tile.backend.bc" -o "$root/rife-tile.backend.ll"

prepare() {
  local variant=$1 template=$2 out entry
  out="$root/gpu-fixture/$variant"
  mkdir -p "$out"
  entry=$(sed -n "s/^define spir_kernel void @\([^ (]*ndrange_parallel_forIZZ6verifyI$template[^ (]*\).*/\1/p" \
    "$root/rife-tile.backend.ll")
  "$llvm/llvm-extract" --recursive "--func=$entry" "$root/rife-tile.backend.bc" -o "$out/shader.bc"
  "$clspv" -x=ir -spv-version=1.5 --arch=spir64 -long-vector "-o=$out/shader.raw.spv" \
    -max-pushconstant-size=128 -max-ubo-size=65536 "$out/shader.bc"
  python "$root/normalize_rife.py" "$out/shader.raw.spv" "$out/shader.reflected.spv" \
    --reflection-name >"$out/normalize.json"
  "${clspv}-reflection" --target-env vulkan1.2 "$out/shader.reflected.spv" -o "$out/shader.reflection.csv"
  spirv-opt --strip-nonsemantic "$out/shader.reflected.spv" -o "$out/shader.spv"
  spirv-val --target-env vulkan1.2 "$out/shader.spv"
  "$onnx_python" "$root/fixture.py" --variant "$variant"
  printf '%s compilé et validé hors ligne\n' "$variant"
}
prepare stride2-ahead Li2ELb0ELb1
prepare stride2-blocked8 Li2ELb1ELb0
g++ -std=c++23 -O2 -Wall -Wextra -Werror -Wno-missing-field-initializers "-I$repo/src" \
  "-I$vulkan_headers" "$root/gpu_probe.cpp" -l:libvulkan.so.1 -o "$root/gpu_probe_cases"
"$root/gpu_probe_cases" --help
