#!/usr/bin/env bash
# Compilation CPU seule, noyaux inchangés de la base RC115 isolée.
set -euo pipefail
job=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(realpath -e "$job/../..")
campaign="$root/build/chantier-nvidia"
base="$campaign/upgrade-11.5-20261130/rc115-stack-only-candidate/src"
trt="$campaign/trt-11.5-candidat/TensorRT-11.5.0.63/include"
stage="$campaign/upgrade-11.5-20261130/cert-exact-stage/stage"
sha256sum -c <<EOF
16d885deb5243eec49ab919de6d8be31ee7d5f59248cbc3c4f60ea794fed2fa4  $base/gpu/cuda/backend/tfix_fused_kernels.cu
4c8d1a390a493ab792c6eef42539c9facc2adc08e134ec4d9c93e329e5a0d963  $base/gpu/cuda/backend/tfix_blend_kernels.cu
2f6ce41786ad1218341ef14e2f465876e54621f453d50a12379550d05955bd94  $base/gpu/cuda/backend/tfix_fused.cuh
218003408e415b91f646d67b23f47d2e9e01acb20aad038ac313895f28287a19  $base/gpu/cuda/backend/tfix_fused_kernels.h
130b5a2acfb76885cbee1838f1fd8e264f23d0dce013d1f9fb2ac4a99c3b6c62  $base/kernels/spec/tfix_fused.h
EOF
for name in tfix_fused_kernels tfix_blend_kernels; do
  /opt/cuda/bin/nvcc -forward-unknown-to-host-compiler -DKIRARI_WITH_NVTX -I"$base" \
    -isystem /opt/cuda/targets/x86_64-linux/include -isystem /opt/cuda/targets/x86_64-linux/include/cccl \
    -O3 -DNDEBUG -std=c++20 --generate-code=arch=compute_89,code=sm_89 -Xcompiler=-fPIC \
    -lineinfo --ptxas-options=--verbose,--warn-on-spills -Werror=all-warnings -Xcompiler=-Wall,-Wextra \
    -x cu -c "$base/gpu/cuda/backend/$name.cu" -o "$job/$name.o" > "$job/$name.ptxas.log" 2>&1
done
g++ -std=c++23 -O3 -DNDEBUG -Werror -Wall -Wextra -I"$base" -isystem "$trt" -isystem /opt/cuda/include \
  -c "$job/window.cpp" -o "$job/window.o"
g++ "$job/window.o" "$job/tfix_fused_kernels.o" "$job/tfix_blend_kernels.o" -L"$stage" -Wl,-rpath,"$stage" \
  -l:libnvinfer.so.11 -L/opt/cuda/lib64 -lcudart -o "$job/window"
LD_LIBRARY_PATH="$stage:/opt/cuda/lib64" "$job/window" --layout
