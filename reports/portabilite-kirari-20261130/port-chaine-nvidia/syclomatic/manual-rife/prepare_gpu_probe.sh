#!/usr/bin/env bash
# Génère les fixtures et compile la sonde, sans énumérer de GPU.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$root/../../../../.." && pwd)
out="$root/gpu-fixture"
clspv="$repo/build/chantier-nvidia/portable-toolchains-v1/clspv-ce-20261124/clspv-main-20261124/bin/clspv"
onnx_python=${KIRARI_ONNX_PYTHON:-/home/ta2b/.local/share/kirari-nvidia-tools/venv/bin/python}
vulkan_headers=${KIRARI_VULKAN_HEADERS:-/home/ta2b/Documents/AnimeJaNai-AutoHDR/vulkan-headers/include}
mkdir -p "$out"
/usr/lib/llvm20/bin/llvm-dis "$root/rife-tile.backend.bc" -o "$out/source.ll"
entry=$(sed -n 's/^define spir_kernel void @\([^ (]*ndrange_parallel_forIZZ6verifyILi1ELb0ELb0[^ (]*\).*/\1/p' "$out/source.ll")
/usr/lib/llvm20/bin/llvm-extract --recursive "--func=$entry" "$root/rife-tile.backend.bc" -o "$out/stride1.bc"
"$clspv" -x=ir -spv-version=1.5 --arch=spir64 -long-vector "-o=$out/stride1.raw.spv" \
  -max-pushconstant-size=128 -max-ubo-size=65536 "$out/stride1.bc"
python "$root/normalize_stride1.py" "$out/stride1.raw.spv" "$out/stride1.reflected.spv" \
  --reflection-name >"$out/normalize.json"
"${clspv}-reflection" --target-env vulkan1.2 "$out/stride1.reflected.spv" -o "$out/stride1.reflection.csv"
spirv-opt --strip-nonsemantic "$out/stride1.reflected.spv" -o "$out/stride1.spv"
spirv-val --target-env vulkan1.2 "$out/stride1.spv"
spirv-dis "$out/stride1.spv" -o "$out/stride1.spvasm"
"$onnx_python" "$root/fixture.py"
g++ -std=c++23 -O2 -Wall -Wextra -Werror -Wno-missing-field-initializers "-I$repo/src" \
  "-I$vulkan_headers" "$root/gpu_probe.cpp" -l:libvulkan.so.1 -o "$root/gpu_probe"
"$root/gpu_probe" --help
