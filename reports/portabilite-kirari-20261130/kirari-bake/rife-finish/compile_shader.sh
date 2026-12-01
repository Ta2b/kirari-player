#!/usr/bin/env bash
# Génère les quatre variantes, sans initialiser Vulkan.
set -euo pipefail
if [[ $# != 2 ]]; then
  echo 'usage : bash compile_shader.sh chemin/slangc répertoire_sortie' >&2
  exit 2
fi
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
slangc=$1
out=$2
mkdir -p -- "$out"
for x in 0 1; do
  for y in 0 1; do
    stem="$out/finish-motion-x$((32 - 16*x))-y$((32 - 16*y))"
    "$slangc" "$here/finish_motion.slang" -target spirv -profile spirv_1_4 -fp-mode precise -entry main \
      "-DX_F16=$x" "-DY_F16=$y" -o "$stem-raw.spv"
    spirv-val --target-env vulkan1.2 "$stem-raw.spv"
    spirv-dis --raw-id "$stem-raw.spv" -o "$stem-raw.spvasm"

    # Le type FP16 ne sert qu'au StorageBuffer et aux conversions qui
    # l'entourent. Retirer les capacités inutiles du dialecte émis par Slang.
    sed -e 's/OpCapability UniformAndStorageBuffer16BitAccess$/OpCapability StorageBuffer16BitAccess/' \
        -e '/^[[:space:]]*OpCapability Float16$/d' "$stem-raw.spvasm" > "$stem.spvasm"
    grep -q 'OpCapability StorageBuffer16BitAccess$' "$stem.spvasm"
    grep -q 'LocalSize 32 8 1$' "$stem.spvasm"
    test "$(grep -c 'FPRoundingMode RTE$' "$stem.spvasm")" -ge 2
    spirv-as --target-env spv1.4 --preserve-numeric-ids "$stem.spvasm" -o "$stem.spv"
    spirv-val --target-env vulkan1.2 "$stem.spv"
  done
done
