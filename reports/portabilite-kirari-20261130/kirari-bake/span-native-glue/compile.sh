#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 2 ]]; then
  echo 'usage : bash compile.sh SDK_SLANG REPERTOIRE_SORTIE' >&2
  exit 2
fi
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
sdk=$1
out=$2
mkdir -p -- "$out"
slangc="$sdk/bin/slangc"
"$slangc" "$here/gate_cat_vertical.slang" -target spirv -profile spirv_1_4 -fp-mode precise -entry main \
  -o "$out/gate-cat-raw.spv"
spirv-val --target-env vulkan1.2 "$out/gate-cat-raw.spv"
spirv-dis --raw-id "$out/gate-cat-raw.spv" -o "$out/gate-cat-raw.spvasm"
sed -e 's/OpCapability UniformAndStorageBuffer16BitAccess$/OpCapability StorageBuffer16BitAccess/' \
    -e '/^[[:space:]]*OpCapability Float16$/d' "$out/gate-cat-raw.spvasm" > "$out/gate-cat.spvasm"
grep -q 'OpCapability StorageBuffer16BitAccess$' "$out/gate-cat.spvasm"
grep -q 'LocalSize 64 1 1$' "$out/gate-cat.spvasm"
grep -q 'FPRoundingMode RTE$' "$out/gate-cat.spvasm"
test "$(grep -c 'OpControlBarrier' "$out/gate-cat.spvasm")" -eq 3
spirv-as --target-env spv1.4 --preserve-numeric-ids "$out/gate-cat.spvasm" -o "$out/gate-cat.spv"
spirv-val --target-env vulkan1.2 "$out/gate-cat.spv"
# La réflexion du SDK NCNN identifie le bloc poussé par son nom de type.
test "$(grep -c 'OpName .* "Params_std430"$' "$out/gate-cat.spvasm")" -eq 1
sed '/OpName .* "Params_std430"$/s/"Params_std430"/"parameter"/' "$out/gate-cat.spvasm" \
  > "$out/gate-cat-ncnn.spvasm"
spirv-as --target-env spv1.4 --preserve-numeric-ids "$out/gate-cat-ncnn.spvasm" -o "$out/gate-cat-ncnn.spv"
spirv-val --target-env vulkan1.2 "$out/gate-cat-ncnn.spv"

"$slangc" "$here/gate_cat_vertical.slang" -target cpp -DCPU_REPLAY=1 -entry main -o "$out/span_gate_cpu_generated.cpp" \
  > "$out/slang-cpp.log" 2>&1
clang++ -O2 -Wall -Wextra -Werror -std=c++20 -ffp-contract=off -isystem "$out" -isystem "$sdk/include/shader-slang" \
  "$here/replay_cpu.cpp" -o "$out/replay_cpu"
