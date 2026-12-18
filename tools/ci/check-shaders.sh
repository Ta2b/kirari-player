#!/usr/bin/env bash
# Each shader of src/kernels/glsl compiles to SPIR-V and passes spirv-val, with the options of
# cmake/KirariSpirv.cmake (the player's minimum Vulkan version, -Werror), in its float16 variant
# (KIRARI_TENSOR_F16) when it reads tensors (it includes tensor.glsl, the tensor_shaders list of
# src/gpu/vulkan/compute). The constants header comes from the same program as the build
# (src/kernels/glsl_main.cpp), compiled here alone: CI's "rules" job has neither dependencies nor a CMake
# configuration.
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
# The target: kMinApiVersion, like cmake/KirariSpirv.cmake.
minor="$(sed -nE 's/.*kMinApiVersion = VK_API_VERSION_1_([0-9]+);.*/\1/p' "$root/src/gpu/vulkan/compute/vulkan.h")"
if [[ -z "$minor" ]]; then
  echo "::error file=src/gpu/vulkan/compute/vulkan.h::kMinApiVersion introuvable"
  exit 1
fi
target_env="vulkan1.$minor"

"${CXX:-c++}" -std=c++23 -O1 -I "$root/src" -o "$work/kirari_kernels_glsl" \
  "$root/src/kernels/glsl.cpp" "$root/src/kernels/glsl_main.cpp"
"$work/kirari_kernels_glsl" "$work/kirari_kernels_spec.glsl"

status=0
count=0
for shader in "$root"/src/kernels/glsl/*.comp; do
  name="$(basename "$shader" .comp)"
  variants=("")
  if grep -q '"tensor.glsl"' "$shader"; then variants=("" "-DKIRARI_TENSOR_F16"); fi
  for define in "${variants[@]}"; do
    spv="$work/$name${define:+_f16}.spv"
    # shellcheck disable=SC2086  # a single word, empty or -D
    if ! glslc --target-env="$target_env" -Werror -I "$work" -I "$root/src/kernels/glsl" $define -o "$spv" "$shader"; then
      echo "::error file=src/kernels/glsl/$name.comp::ne compile pas${define:+ en float16}"
      status=1
      continue
    fi
    if ! spirv-val --target-env "$target_env" "$spv"; then
      echo "::error file=src/kernels/glsl/$name.comp::SPIR-V refusé par spirv-val${define:+ en float16}"
      status=1
    fi
    count=$((count + 1))
  done
done
echo "$count modules SPIR-V vérifiés"
exit $status
