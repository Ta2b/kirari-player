#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 2 ]]; then
  echo 'usage : bash compile.sh chemin/slangc répertoire_sortie' >&2
  exit 2
fi
here=$(cd -- "$(dirname -- "$0")" && pwd)
out=$2
mkdir -p -- "$out"
"$1" "$here/glue65.slang" -target spirv -profile spirv_1_5 -fp-mode precise -entry main -o "$out/glue65-raw.spv"
spirv-val --target-env vulkan1.2 "$out/glue65-raw.spv"
spirv-dis --raw-id "$out/glue65-raw.spv" -o "$out/glue65-raw.spvasm"
sed 's/OpCapability UniformAndStorageBuffer16BitAccess$/OpCapability StorageBuffer16BitAccess/' \
  "$out/glue65-raw.spvasm" > "$out/glue65-coop.spvasm"
grep -q 'FPRoundingMode RTE$' "$out/glue65-coop.spvasm"
grep -q 'OpCooperativeMatrixMulAddKHR' "$out/glue65-coop.spvasm"
grep -q 'Fma ' "$out/glue65-coop.spvasm"
spirv-as --target-env spv1.5 --preserve-numeric-ids "$out/glue65-coop.spvasm" -o "$out/glue65-coop.spv"
spirv-val --target-env vulkan1.2 "$out/glue65-coop.spv"

"$1" "$here/glue65.slang" -target spirv -profile spirv_1_5 -fp-mode precise \
  -DGLUE65_NCNN_FRONTIER=1 -entry main -o "$out/glue65-ncnn-raw.spv"
spirv-val --target-env vulkan1.2 "$out/glue65-ncnn-raw.spv"
spirv-dis --raw-id "$out/glue65-ncnn-raw.spv" -o "$out/glue65-ncnn-raw.spvasm"
test "$(grep -cE 'OpName %[0-9]+ "FrontierParams_std430"$' "$out/glue65-ncnn-raw.spvasm")" = 1
sed -E 's/OpCapability UniformAndStorageBuffer16BitAccess$/OpCapability StorageBuffer16BitAccess/;
        s/(OpName %[0-9]+ )"FrontierParams_std430"$/\1"parameter"/' \
  "$out/glue65-ncnn-raw.spvasm" > "$out/glue65-ncnn-coop.spvasm"
spirv-as --target-env spv1.5 --preserve-numeric-ids "$out/glue65-ncnn-coop.spvasm" -o "$out/glue65-ncnn-coop.spv"
spirv-val --target-env vulkan1.2 "$out/glue65-ncnn-coop.spv"
