#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 2 ]]; then
  echo "usage : bash compile_shader.sh chemin/slangc répertoire_sortie" >&2
  exit 2
fi

here=$(cd -- "$(dirname -- "$0")" && pwd)
slangc=$1
out=$2
mkdir -p -- "$out"

"$slangc" "$here/warp_blend.slang" -target spirv -profile spirv_1_4 -fp-mode precise -entry main \
  -o "$out/warp_blend-raw.spv"
spirv-val --target-env vulkan1.2 "$out/warp_blend-raw.spv"
spirv-dis --raw-id "$out/warp_blend-raw.spv" -o "$out/warp_blend-raw.spvasm"

# Slang déclare deux capacités FP16 supplémentaires alors que les seuls usages de half
# sont les accès StorageBuffer et les conversions qui les entourent. Restreindre les
# capacités déclarées au profil de stockage activé par le VkDevice de Kirari.
sed -e 's/OpCapability UniformAndStorageBuffer16BitAccess$/OpCapability StorageBuffer16BitAccess/' \
    -e '/^[[:space:]]*OpCapability Float16$/d' \
    "$out/warp_blend-raw.spvasm" > "$out/warp_blend.spvasm"
grep -q 'OpCapability StorageBuffer16BitAccess$' "$out/warp_blend.spvasm"
grep -q 'FPRoundingMode RTE$' "$out/warp_blend.spvasm"
spirv-as --target-env spv1.4 --preserve-numeric-ids "$out/warp_blend.spvasm" -o "$out/warp_blend.spv"
spirv-val --target-env vulkan1.2 "$out/warp_blend.spv"
