#!/usr/bin/env bash
# SPDX-License-Identifier: MPL-2.0
# Produit et vérifie les quatre shaders de permutations du RIFE 4.25 B2.
set -euo pipefail
ulimit -c 0

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(git -C "$here" rev-parse --show-toplevel)
build="$repo/build/chantier-nvidia"
pool="$build/portable-syclomatic-pool-20261130"
overlay="$build/upgrade-11.5-20261130/span-vertical-port/syclomatic/curand-headers"
acpp="$build/portable-adaptivecpp-vulkan-source-v1/install-vulkan-ce-v1"
clspv="$build/portable-toolchains-v1/clspv-ce-20261124/clspv-main-20261124/bin"
llvm=/usr/lib/llvm20/bin
out=$(realpath -m "${1:-$build/graph-recipe-probe/rife-syclomatic-reorder-v1}")
mkdir "$out"
mkdir "$out/generated" "$out/hcf" "$out/appdb"

run() {
  local name=$1 rc=0
  shift
  printf '%q ' "$@" >"$out/$name.command"
  printf '\n' >>"$out/$name.command"
  "$@" >"$out/$name.log" 2>&1 || rc=$?
  printf '%s\n' "$rc" >"$out/$name.exit"
  if ((rc != 0)); then
    tail -n 25 "$out/$name.log" >&2
    return "$rc"
  fi
}

source="$here/reorder.cu"
run dpct "$pool/tool/bin/dpct" --no-dpcpp-extensions=all "--in-root=$here" \
  "--out-root=$out/generated" "--cuda-include-path=$pool/cuda12/include" "$source" -- -std=c++20 \
  -nocudalib -I "$overlay"
run adapt python "$here/adapt_reorder.py" "$out/generated/reorder.dp.cpp" "$out/reorder.acpp.cpp"
run nvcc /opt/cuda/bin/nvcc -std=c++20 -O2 --fmad=false -arch=sm_89 -Xptxas=-v,--warn-on-spills \
  -c "$source" -o "$out/reorder.cuda.o"
run acpp "$acpp/bin/acpp" --acpp-targets=generic -O2 -ffp-contract=off -std=c++20 "-I$out" \
  "$here/reorder_cpu.cpp" -o "$out/reorder_cpu"
run cpu env "ACPP_HCF_DUMP_DIRECTORY=$out/hcf" "ACPP_APPDB_DIR=$out/appdb" ACPP_VISIBILITY_MASK=omp \
  OMP_NUM_THREADS=2 "$out/reorder_cpu"
mapfile -t hcf_paths < <(find "$out/hcf" -maxdepth 1 -name '*.hcf')
test "${#hcf_paths[@]}" -eq 1
run llvm-ir env "LD_LIBRARY_PATH=$acpp/lib:$acpp/lib/hipSYCL/llvm-to-backend" \
  "$acpp/bin/hipSYCL/llvm-to-backend/llvm-to-clspv-tool" --ir --build-opt known-group-size-x=256 \
  --build-opt known-group-size-y=1 --build-opt known-group-size-z=1 \
  --build-opt spirv-dynamic-local-mem-allocation-size=0 --build-opt -max-pushconstant-size=128 \
  --build-opt -max-ubo-size=65536 "${hcf_paths[0]}" "$out/reorder.backend.bc" llvm-ir.global
run llvm-dis "$llvm/llvm-dis" "$out/reorder.backend.bc" -o "$out/reorder.backend.ll"
for kind in copy depth; do
  for bits in 16 32; do
    signature=j
    if [[ $bits == 16 ]]; then signature=t; fi
    mapfile -t entries < <(sed -nE 's/^define spir_kernel void @(")?([^"(]*dispatch20ndrange[^"(]*launch_rife_'"$kind"'I'"$signature"'[^"(]*)(")?\(.*/\2/p' \
        "$out/reorder.backend.ll")
    test "${#entries[@]}" -eq 1
    name="rife_${kind}_u${bits}"
    variant="$out/$name"
    run "$name.extract" "$llvm/llvm-extract" --recursive "--func=${entries[0]}" "$out/reorder.backend.bc" \
      -o "$variant.bc"
    run "$name.name" "$llvm/opt" -passes=instnamer -S "$variant.bc" -o "$variant.named.ll"
    run "$name.trim" python "$here/trim_padding.py" "$variant.named.ll" "$variant.ll"
    run "$name.assemble" "$llvm/llvm-as" "$variant.ll" -o "$variant.trimmed.bc"
    run "$name.logical" "$clspv/clspv" -x=ir -spv-version=1.5 --arch=spir64 -long-vector \
      -max-pushconstant-size=128 -max-ubo-size=65536 "-o=$variant.logical.spv" "$variant.trimmed.bc"
    run "$name.raw-val" spirv-val --target-env vulkan1.2 "$variant.logical.spv"
    run "$name.reflection" "$clspv/clspv-reflection" --target-env spv1.5 "$variant.logical.spv" \
      -o "$variant.reflect.csv"
    run "$name.strip" spirv-opt --strip-nonsemantic "$variant.logical.spv" -o "$variant.stripped.spv"
    run "$name.abi" python -B "$here/verify_reorder.py" "$variant" "$kind" "$bits"
    run "$name.val" spirv-val --target-env vulkan1.2 "$variant.spv"
    run "$name.disassembly" spirv-dis "$variant.spv" -o "$variant.spvasm"
  done
done
cat "$out/cpu.log"
printf 'Quatre shaders Vulkan et leurs ABI dans %s\n' "$out"
