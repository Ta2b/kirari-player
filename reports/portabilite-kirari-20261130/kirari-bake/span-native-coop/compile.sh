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
for n in 8 16; do
  b="$out/n$n"
  mkdir -p "$b"
  # Slang 2026.18.2 infère le KHR. Le compilateur refuse de l'ajouter explicitement
  # à spirv_1_5, alors que le module inféré passe spirv-val sur Vulkan 1.2.
  "$slangc" "$here/vertical_relu.slang" -DOUTPUT_TILE="$n" -target spirv -profile spirv_1_5 \
    -fp-mode precise -warnings-as-errors all -warnings-disable 41012 -entry main -o "$b/raw.spv"
  spirv-val --target-env vulkan1.2 "$b/raw.spv"
  spirv-dis --raw-id "$b/raw.spv" -o "$b/raw.spvasm"
  test "$(grep -c 'OpName .* "Params_std430"$' "$b/raw.spvasm")" -eq 1
  sed -e 's/OpCapability UniformAndStorageBuffer16BitAccess$/OpCapability StorageBuffer16BitAccess/' \
    -e '/OpName .* "Params_std430"$/s/"Params_std430"/"parameter"/' "$b/raw.spvasm" > "$b/vertical-relu.spvasm"
  spirv-as --target-env spv1.5 --preserve-numeric-ids "$b/vertical-relu.spvasm" -o "$b/vertical-relu.spv"
  spirv-val --target-env vulkan1.2 "$b/vertical-relu.spv"
  python3 "$here/check_asm.py" "$b/vertical-relu.spvasm" "$n" > "$b/static-ir.json"

  "$slangc" "$here/vertical_relu.slang" -DOUTPUT_TILE="$n" -DCPU_REPLAY=1 -target cpp \
    -warnings-as-errors all -warnings-disable 56005,40100 -entry main -o "$b/coop_cpu_generated.cpp"
  clang++ -DOUTPUT_TILE="$n" -O2 -Wall -Wextra -Werror -std=c++20 -ffp-contract=off -isystem "$b" \
    -isystem "$sdk/include/shader-slang" "$here/replay_cpu.cpp" -o "$b/replay_cpu"
done
