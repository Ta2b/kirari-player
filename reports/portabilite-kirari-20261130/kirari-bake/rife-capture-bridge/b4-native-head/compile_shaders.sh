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
for spec in scalar:0 coop:1; do
  variant=${spec%:*}
  mode=${spec#*:}
  target="$out/b4-$variant"
  "$slangc" "$here/b4_native_head.slang" -target spirv -profile spirv_1_5 -fp-mode precise -DB4_COOP="$mode" \
    -entry main -o "$target-raw.spv"
  spirv-val --target-env vulkan1.2 "$target-raw.spv"
  spirv-dis --raw-id "$target-raw.spv" -o "$target-raw.spvasm"
  sed 's/OpCapability UniformAndStorageBuffer16BitAccess$/OpCapability StorageBuffer16BitAccess/' \
    "$target-raw.spvasm" > "$target.spvasm"
  if [[ $mode == 0 ]]; then
    sed -i '/^[[:space:]]*OpCapability Float16$/d' "$target.spvasm"
  fi
  grep -q 'FPRoundingMode RTE$' "$target.spvasm"
  spirv-as --target-env spv1.5 --preserve-numeric-ids "$target.spvasm" -o "$target.spv"
  spirv-val --target-env vulkan1.2 "$target.spv"
done
