#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 2 ]]; then
  echo 'usage : bash compile.sh SDK_SLANG SORTIE' >&2
  exit 2
fi
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
sdk=$1
out=$2
mkdir -p "$out"
slangc="$sdk/bin/slangc"
names=(planar rgba16 rgb10a2 planar-rgba16 planar-rgb10a2)
sinks=(0 1 2 1 2)
dual=(0 0 0 1 1)
for variant in 0 1 2 3 4; do
  name=${names[$variant]}
  sink=${sinks[$variant]}
  simultaneous=${dual[$variant]}
  b="$out/$name"
  mkdir -p "$b"
  "$slangc" "$here/pixel.slang" -DPIXEL_SINK="$sink" -DDUAL_OUTPUT="$simultaneous" -target spirv -profile spirv_1_4 \
    -fp-mode precise -warnings-as-errors all -entry main -o "$b/raw.spv"
  spirv-val --target-env vulkan1.2 "$b/raw.spv"
  spirv-dis --raw-id "$b/raw.spv" -o "$b/raw.spvasm"
  test "$(grep -c 'OpControlBarrier' "$b/raw.spvasm")" -eq 1
  test "$(grep -c 'OpName .* "Params_std430"$' "$b/raw.spvasm")" -eq 1
  grep -q 'LocalSize 16 1 1$' "$b/raw.spvasm"
  if [[ $sink == 0 || $simultaneous == 1 ]]; then
    grep -q 'FPRoundingMode RTE$' "$b/raw.spvasm"
  fi
  if [[ $sink == 1 ]]; then
    grep -q 'OpTypeImage .* Rgba16$' "$b/raw.spvasm"
  elif [[ $sink == 2 ]]; then
    grep -q 'OpTypeImage .* Rgb10A2$' "$b/raw.spvasm"
  fi
  sed -e 's/OpCapability UniformAndStorageBuffer16BitAccess$/OpCapability StorageBuffer16BitAccess/' \
    -e '/^[[:space:]]*OpCapability Float16$/d' \
    -e '/OpName .* "Params_std430"$/s/"Params_std430"/"parameter"/' "$b/raw.spvasm" > "$b/pixel.spvasm"
  spirv-as --target-env spv1.4 --preserve-numeric-ids "$b/pixel.spvasm" -o "$b/pixel.spv"
  spirv-val --target-env vulkan1.2 "$b/pixel.spv"
  "$slangc" "$here/pixel.slang" -DPIXEL_SINK="$sink" -DDUAL_OUTPUT="$simultaneous" -DCPU_REPLAY=1 -target cpp \
    -warnings-as-errors all -warnings-disable 56005,40100 -entry main -o "$b/pixel_cpu_generated.cpp"
  clang++ -DPIXEL_SINK="$sink" -DDUAL_OUTPUT="$simultaneous" -O2 -Wall -Wextra -Werror -std=c++20 -ffp-contract=off -isystem "$b" \
    -isystem "$sdk/include/shader-slang" "$here/replay_cpu.cpp" -o "$b/replay_cpu"
done
