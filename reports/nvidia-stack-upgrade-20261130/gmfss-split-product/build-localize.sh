#!/usr/bin/env bash
# Construction hôte seulement : aucun nvcc et aucun programme CUDA exécuté.
set -euo pipefail
[[ ( $# == 1 || ( $# == 2 && ( $2 == --expanded-plan-diagnostic || $2 == --fp32-plan-diagnostic ) ) ) && -d $1 ]]
kit=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
root=$(cd -- "$kit/../../.." && pwd -P)
out=$(realpath -- "$1")
[[ ! -e $out/extract-ifnet && ! -e $out/run-split ]]
campaign="$root/build/chantier-nvidia"
candidate="$campaign/upgrade-11.5-20261130"
lib="$candidate/build/src"
trt="$campaign/trt-11.5-candidat/TensorRT-11.5.0.63/include"
runtime="$candidate/runtime-exact"
cuda=/opt/cuda/targets/x86_64-linux
archive="$lib/gpu/cuda/backend/libkirari_backend_tensorrt_kernels.a"
[[ $(sha256sum -- "$archive" | cut -d ' ' -f 1) == bda4963fda65783399aee3ad4194920439874358ee741420dc5fb3978d32b16a ]]
boundary=$(rg -m1 -o 'KIRARI_BOUNDARY_HASH=0x[0-9a-f]+ULL' "$candidate/build/build.ninja")
common=(-std=c++23 -O2 -DNDEBUG -Wall -Wextra -Werror -Wno-missing-field-initializers
        "-D$boundary" "-I$candidate/src/src" "$kit/localize_probe.cpp")
if [[ $# == 2 && $2 == --expanded-plan-diagnostic ]]; then common+=(-DGMFSS_EXPANDED_PLAN_DIAGNOSTIC); fi
if [[ $# == 2 && $2 == --fp32-plan-diagnostic ]]; then common+=(-DGMFSS_FP32_PLAN_DIAGNOSTIC); fi
prepare=("$lib/prepare/libkirari_prepare.a" "$lib/gpu/ir/libkirari_gpu_ir.a"
         "$lib/kernels/libkirari_kernels.a"
         "$lib/core/libkirari_core.a" "$lib/core/libkirari_core_log.a"
         /home/ta2b/ajp-deps-main/lib/libspdlog.a -lz -pthread -ldl)
TMPDIR="$out" /usr/bin/c++ "${common[@]}" -DGMFSS_CPU_EXTRACT_ONLY "${prepare[@]}" -o "$out/extract-ifnet"
TMPDIR="$out" /usr/bin/c++ "${common[@]}" -isystem "$trt" -isystem "$cuda/include" \
  "$archive" "${prepare[@]}" "-L$runtime" "-L$cuda/lib" -l:libnvinfer.so.11 -l:libcudart.so.13 -o "$out/run-split"
sha256sum "$archive" "$out/extract-ifnet" "$out/run-split"
