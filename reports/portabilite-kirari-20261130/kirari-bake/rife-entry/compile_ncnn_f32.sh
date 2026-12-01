#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 2 ]]; then
  echo "usage : bash compile_ncnn_f32.sh chemin/slangc répertoire_sortie" >&2
  exit 2
fi

here=$(cd -- "$(dirname -- "$0")" && pwd)
slangc=$1
out=$2
mkdir -p -- "$out"

for shader in rife_entry_ncnn_f32 pair_rgb_to_f32 prepare_pair; do
  "$slangc" "$here/$shader.slang" -target spirv -profile spirv_1_4 -fp-mode precise -entry main \
    -o "$out/$shader-raw.spv"
  spirv-val --target-env vulkan1.2 "$out/$shader-raw.spv"
  spirv-dis --raw-id "$out/$shader-raw.spv" -o "$out/$shader-raw.spvasm"

  # Le profil emprunté de Kirari expose le stockage FP16, sans arithmétique FP16.
  sed -e 's/OpCapability UniformAndStorageBuffer16BitAccess$/OpCapability StorageBuffer16BitAccess/' \
      -e '/^[[:space:]]*OpCapability Float16$/d' \
      "$out/$shader-raw.spvasm" > "$out/$shader.spvasm"
  if [[ $shader == prepare_pair ]]; then
    # Les mots 16 bits ne servent qu'au stockage. NCNN reconnaît le bloc push
    # par le nom de débogage de son type.
    sed -i -E '/^[[:space:]]*OpCapability Int16$/d; s/(OpName %[0-9]+ )"PairParams_std430"$/\1"parameter"/' \
      "$out/$shader.spvasm"
  fi
  grep -q 'OpCapability StorageBuffer16BitAccess$' "$out/$shader.spvasm"
  spirv-as --target-env spv1.4 --preserve-numeric-ids "$out/$shader.spvasm" -o "$out/$shader.spv"
  spirv-val --target-env vulkan1.2 "$out/$shader.spv"
done
