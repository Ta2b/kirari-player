#!/usr/bin/env bash
# Compile statiquement cinq variantes CoopMat, sans création de périphérique.
set -euo pipefail
here=$(dirname "$(realpath "$0")")
compiler=${SLANGC:?Définir SLANGC vers le compilateur Slang existant}
for spec in 'rife-c16-acc32 16 0 1' 'span-c48-acc32 48 0 0' 'span-c64-acc32 64 0 0' 'span-c48-acc16 48 1 0' 'span-c64-acc16 64 1 0'; do
    read -r name channels acc16 rife <<< "$spec"
    "$compiler" "$here/coopmat_probe.slang" -entry main -target spirv -profile spirv_1_5 -O3 \
        -DCHANNELS="$channels" -DACC16="$acc16" -DRIFE_EPILOGUE="$rife" -o "$here/$name.spv"
    spirv-val --target-env vulkan1.2 "$here/$name.spv"
    sha256sum "$here/$name.spv"
    spirv-dis "$here/$name.spv" | rg 'OpTypeCooperativeMatrixKHR|OpCooperativeMatrixMulAddKHR|OpExecutionMode.*LocalSize'
done
