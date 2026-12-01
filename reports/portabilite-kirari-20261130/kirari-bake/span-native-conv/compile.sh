#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo 'usage : bash compile.sh SDK_SLANG SORTIE [stem|gate]' >&2
  exit 2
fi
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
sdk=$1
out=$2
source=c1_relu
output=c1-relu
barriers=1
defines=()
if [[ $# == 3 ]]; then
  case $3 in
    stem) source=stem; output=stem; barriers=0; defines=(-DSPAN_STEM) ;;
    gate) source=c3_gate; output=c3-gate; barriers=2; defines=(-DSPAN_GATE) ;;
    *) exit 2 ;;
  esac
fi
mkdir -p "$out"
slangc="$sdk/bin/slangc"
"$slangc" "$here/$source.slang" -target spirv -profile spirv_1_4 -fp-mode precise -warnings-as-errors all -entry main \
  -o "$out/$output-raw.spv"
spirv-val --target-env vulkan1.2 "$out/$output-raw.spv"
spirv-dis --raw-id "$out/$output-raw.spv" -o "$out/$output-raw.spvasm"
test "$(grep -c 'OpControlBarrier' "$out/$output-raw.spvasm" || true)" -eq "$barriers"
test "$(grep -c 'OpName .* "Params_std430"$' "$out/$output-raw.spvasm")" -eq 1
grep -q 'LocalSize 64 1 1$' "$out/$output-raw.spvasm"
grep -q 'FPRoundingMode RTE$' "$out/$output-raw.spvasm"
sed -e 's/OpCapability UniformAndStorageBuffer16BitAccess$/OpCapability StorageBuffer16BitAccess/' \
  -e '/^[[:space:]]*OpCapability Float16$/d' \
  -e '/OpName .* "Params_std430"$/s/"Params_std430"/"parameter"/' "$out/$output-raw.spvasm" \
  > "$out/$output.spvasm"
spirv-as --target-env spv1.4 --preserve-numeric-ids "$out/$output.spvasm" -o "$out/$output.spv"
spirv-val --target-env vulkan1.2 "$out/$output.spv"

"$slangc" "$here/$source.slang" -target cpp -DCPU_REPLAY=1 -warnings-as-errors all -warnings-disable 56005,40100 -entry main -o "$out/span_cpu_generated.cpp"
clang++ "${defines[@]}" -O2 -Wall -Wextra -Werror -std=c++20 -ffp-contract=off -isystem "$out" \
  -isystem "$sdk/include/shader-slang" "$here/replay_cpu.cpp" -o "$out/replay_cpu"
