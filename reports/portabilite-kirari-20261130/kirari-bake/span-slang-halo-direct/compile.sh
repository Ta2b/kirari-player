#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 3 ]]; then
  echo 'usage : bash compile.sh SDK_SLANG INCLUDE_VULKAN SORTIE' >&2
  exit 2
fi
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$here/../../../.." && pwd)
out=$3
mkdir -p "$out"
"$1/bin/slangc" "$here/halo_relu.slang" -target spirv -profile spirv_1_5 -fp-mode precise -O3 \
    -warnings-as-errors all -warnings-disable 41012 -entry main -o "$out/halo-relu.spv"
spirv-val --target-env vulkan1.2 "$out/halo-relu.spv"
spirv-dis --raw-id "$out/halo-relu.spv" -o "$out/halo-relu.spvasm"
python3 -B "$here/check_ir.py" "$out/halo-relu.spvasm" > "$out/static-ir.json"
c++ -std=c++23 -O2 -Wall -Wextra -Wpedantic -Werror -Wno-missing-field-initializers \
    -I "$repo/src" -isystem "$2" "$here/replay.cpp" -l:libvulkan.so.1 -o "$out/replay"
sha256sum "$out/halo-relu.spv" "$out/replay" > "$out/SHA256SUMS"
