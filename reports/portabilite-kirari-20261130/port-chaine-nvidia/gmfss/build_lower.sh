#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 4 ]]; then
  printf 'Usage : bash %s SOURCE_RC11 BUILD_KIRARI INCLUDE_VULKAN SORTIE\n' "$0" >&2
  exit 2
fi

here=$(cd -- "$(dirname -- "$0")" && pwd)
source_dir=$1
build=$2
include=$3
out=$4

boundary=$(jq -er '[.[] | select(.file | endswith("/onnx_info_main.cpp"))][0].command' \
  "$build/compile_commands.json" | rg -o -- '-DKIRARI_BOUNDARY_HASH=0x[0-9a-f]+ULL')
c++ -std=c++23 -O2 -Wall -Wextra -Wpedantic -Werror -Wno-missing-field-initializers -DVK_NO_PROTOTYPES "$boundary" \
  -isystem "$include" -I "$source_dir/src" "$here/lower.cpp" \
  -Wl,--start-group \
  "$build/src/gpu/vulkan/backend/libkirari_vk_backend.a" \
  "$build/src/gpu/ir/libkirari_gpu_ir.a" \
  "$build/src/kernels/libkirari_kernels.a" \
  "$build/src/gpu/vulkan/compute/libkirari_vk_compute.a" \
  "$build/src/core/libkirari_core_os.a" \
  "$build/src/prepare/libkirari_prepare.a" \
  "$build/src/core/libkirari_core.a" \
  "$build/src/gpu/span_fp8/libkirari_gpu_span_fp8_onnx.a" \
  "$build/src/core/libkirari_core_log.a" \
  "$build/src/gpu/span_fp8/libkirari_gpu_span_fp8.a" \
  -Wl,--end-group -ldl -lz "$(dirname -- "$include")/lib/libspdlog.a" -o "$out"
