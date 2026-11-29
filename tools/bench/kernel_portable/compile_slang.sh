#!/usr/bin/env bash
# Slang génère le SPIR-V Vulkan et le source MSL du même stencil C64.
set -euo pipefail
out=${1:?Indiquer le répertoire où écrire les shaders}
compiler=${SLANGC:-slangc}
here=$(cd -- "$(dirname -- "$0")" && pwd)
mkdir -p "$out"
"$compiler" "$here/c64.slang" -entry main -target spirv -O3 \
    -DMATRIX_M="${MATRIX_M:-16}" -DMATRIX_N="${MATRIX_N:-16}" -DMATRIX_K="${MATRIX_K:-16}" \
    -DLANES="${LANES:-32}" -o "$out/pc.spv"
"$compiler" "$here/c64.slang" -entry main -target metal -O3 \
    -DMATRIX_M=8 -DMATRIX_N=8 -DMATRIX_K=8 -DLANES=32 -o "$out/apple.metal"
