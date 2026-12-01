#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 2 ]]; then
  echo "usage : bash compile_shaders.sh chemin/slangc répertoire_sortie" >&2
  exit 2
fi

here=$(cd -- "$(dirname -- "$0")" && pwd)
slangc=$1
out=$2
mkdir -p -- "$out"

for shader in rife_entry x0_to_f32 update_pair_time; do
  "$slangc" "$here/$shader.slang" -target spirv -profile spirv_1_4 -fp-mode precise -entry main \
    -o "$out/$shader-raw.spv"
  spirv-val --target-env vulkan1.2 "$out/$shader-raw.spv"
  spirv-dis --raw-id "$out/$shader-raw.spv" -o "$out/$shader-raw.spvasm"

  # Ne demander que la fonctionnalité de stockage 16 bits activée dans le VkDevice de Kirari.
  sed -e 's/OpCapability UniformAndStorageBuffer16BitAccess$/OpCapability StorageBuffer16BitAccess/' \
      -e '/^[[:space:]]*OpCapability Float16$/d' \
      -e '/OpName .* "TimeParams_std430"$/s/"TimeParams_std430"/"parameter"/' \
      "$out/$shader-raw.spvasm" > "$out/$shader.spvasm"
  grep -q 'OpCapability StorageBuffer16BitAccess$' "$out/$shader.spvasm"
  spirv-as --target-env spv1.4 --preserve-numeric-ids "$out/$shader.spvasm" -o "$out/$shader.spv"
  spirv-val --target-env vulkan1.2 "$out/$shader.spv"
done
grep -q 'FPRoundingMode RTE$' "$out/rife_entry.spvasm"
