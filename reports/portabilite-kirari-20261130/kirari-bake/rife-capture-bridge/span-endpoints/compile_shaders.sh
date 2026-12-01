#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 2 ]]; then
  echo 'usage : bash compile_shaders.sh chemin/slangc répertoire_sortie' >&2
  exit 2
fi

here=$(cd -- "$(dirname -- "$0")" && pwd)
slangc=$1
out=$2
mkdir -p -- "$out"
for name in span_crop_f32 span_pack_f16; do
  "$slangc" "$here/$name.slang" -target spirv -profile spirv_1_4 -fp-mode precise -entry main \
    -o "$out/$name-raw.spv"
  spirv-val --target-env vulkan1.2 "$out/$name-raw.spv"
  spirv-dis --raw-id "$out/$name-raw.spv" -o "$out/$name-raw.spvasm"
  sed -e 's/OpCapability UniformAndStorageBuffer16BitAccess$/OpCapability StorageBuffer16BitAccess/' \
      -e '/^[[:space:]]*OpCapability Float16$/d' "$out/$name-raw.spvasm" > "$out/$name.spvasm"
  grep -q 'OpCapability StorageBuffer16BitAccess$' "$out/$name.spvasm"
  spirv-as --target-env spv1.4 --preserve-numeric-ids "$out/$name.spvasm" -o "$out/$name.spv"
  spirv-val --target-env vulkan1.2 "$out/$name.spv"
done
grep -q 'FPRoundingMode RTE$' "$out/span_pack_f16.spvasm"
