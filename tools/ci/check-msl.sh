#!/usr/bin/env bash
# Each SPIR-V module of the player (kernels and networks of the Vulkan backend) translated to Metal the way
# MoltenVK does it (SPIRV-Cross, under "using namespace metal;"), then compiled by Apple's Metal compiler.
# spirv-val does not see what only fails in Metal: a GLSL function named like a Metal type (mesh, metal::mesh)
# makes its call ambiguous, and MoltenVK then refuses the pipeline (VK_ERROR_INITIALIZATION_FAILED). macOS
# only; Homebrew's spirv-cross and spirv-tools.
#
# Modules with cooperative matrices are left out, by name: MoltenVK does not offer VK_KHR_cooperative_matrix,
# and net_lower_conv.cpp only picks them on a device that offers it.
#   tools/ci/check-msl.sh build/macos-release
set -euo pipefail
build="${1:?dossier de construction}"
command -v spirv-cross >/dev/null || brew install --quiet spirv-cross
command -v spirv-dis >/dev/null || brew install --quiet spirv-tools
# Xcode 26 ships the Metal compiler separately.
xcrun -sdk macosx metal --version >/dev/null 2>&1 || xcodebuild -downloadComponent MetalToolchain
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

status=0
count=0
while IFS= read -r -d '' spv; do
  name="$(basename "$spv" .spv)"
  spirv-dis -o "$work/$name.spvasm" "$spv"
  if grep -q 'OpCapability CooperativeMatrixKHR' "$work/$name.spvasm"; then
    echo "$name : matrices coopératives, absentes sous MoltenVK : écarté"
    continue
  fi
  if ! spirv-cross --msl --msl-version 30100 --output "$work/$name.metal" "$spv" 2>"$work/$name.log"; then
    echo "::error::$name : SPIRV-Cross ne le traduit pas en Metal"
    cat "$work/$name.log"
    status=1
    continue
  fi
  if ! xcrun -sdk macosx metal -std=metal3.1 -c "$work/$name.metal" -o "$work/$name.air" 2>"$work/$name.log"; then
    echo "::error::$name : le compilateur Metal le refuse"
    cat "$work/$name.log"
    status=1
    continue
  fi
  count=$((count + 1))
done < <(find "$build/src/gpu/vulkan" -name '*.spv' -print0)
if [[ $count -eq 0 && $status -eq 0 ]]; then
  echo "::error::aucun module SPIR-V sous $build/src/gpu/vulkan"
  exit 1
fi
echo "$count modules SPIR-V traduits en Metal et compilés"
exit $status
