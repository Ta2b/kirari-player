#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 2 ]]; then
  echo 'usage : bash compile_shader.sh chemin/slangc répertoire_sortie' >&2
  exit 2
fi

here=$(cd -- "$(dirname -- "$0")" && pwd)
slangc=$1
out=$2
mkdir -p -- "$out"
"$slangc" "$here/final_motion_warp.slang" -target spirv -profile spirv_1_4 -fp-mode precise -entry main \
  -o "$out/final_motion_warp-raw.spv"
spirv-val --target-env vulkan1.2 "$out/final_motion_warp-raw.spv"
spirv-dis --raw-id "$out/final_motion_warp-raw.spv" -o "$out/final_motion_warp-raw.spvasm"
# Resserre les capacités au stockage 16 bits déjà activé sur le périphérique emprunté.
sed -e 's/OpCapability UniformAndStorageBuffer16BitAccess$/OpCapability StorageBuffer16BitAccess/' \
    -e '/^[[:space:]]*OpCapability Float16$/d' \
    "$out/final_motion_warp-raw.spvasm" > "$out/final_motion_warp.spvasm"
grep -q 'OpCapability StorageBuffer16BitAccess$' "$out/final_motion_warp.spvasm"
grep -q 'FPRoundingMode RTE$' "$out/final_motion_warp.spvasm"
spirv-as --target-env spv1.4 --preserve-numeric-ids "$out/final_motion_warp.spvasm" -o "$out/final_motion_warp.spv"
spirv-val --target-env vulkan1.2 "$out/final_motion_warp.spv"
