#!/usr/bin/env bash
# SPDX-License-Identifier: MPL-2.0
# Produit le shader Vulkan, puis vérifie la même source SYCL sur le CPU.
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
vulkan_prefix=${KIRARI_DEPS_PREFIX:-$HOME/ajp-deps-main}
recipe="$here/../../../graph-recipe-probe"
default_fixture="$build/graph-recipe-probe/span-vulkan-replay-v1/crop-b28"
onnx_python=${KIRARI_ONNX_PYTHON:-/home/ta2b/.local/share/kirari-nvidia-tools/venv/bin/python}
out=$(realpath -m "${1:-$build/graph-recipe-probe/span-syclomatic-replay-v4}")
fixture=$(realpath "${2:-$default_fixture}")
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

source="$here/input/span_replay.cu"
run dpct "$pool/tool/bin/dpct" --no-dpcpp-extensions=all "--in-root=$here/input" \
  "--out-root=$out/generated" "--cuda-include-path=$pool/cuda12/include" "$source" -- -std=c++20 \
  -nocudalib -I "$overlay"
run adapt python "$here/adapt.py" "$out/generated/span_replay.dp.cpp" "$out/span_replay.acpp.cpp"
run nvcc /opt/cuda/bin/nvcc -std=c++20 -O2 --fmad=false -arch=sm_89 -Xptxas=-v,--warn-on-spills \
  -c "$source" -o "$out/span_replay.cuda.o"
run acpp "$acpp/bin/acpp" --acpp-targets=generic -O2 -ffp-contract=off -std=c++20 "-I$out" \
  "$here/cpu_runner.cpp" -o "$out/span_replay_sycl_cpu"
run cpu env "ACPP_HCF_DUMP_DIRECTORY=$out/hcf" "ACPP_APPDB_DIR=$out/appdb" ACPP_VISIBILITY_MASK=omp \
  OMP_NUM_THREADS=2 "$out/span_replay_sycl_cpu" "$fixture" "$out/output.cpu.raw"
run compare env OPENBLAS_NUM_THREADS=1 "$onnx_python" -B "$recipe/prepare_span_replay_gpu.py" \
  "$fixture" --compare "$out/output.cpu.raw"

mapfile -t hcf_paths < <(find "$out/hcf" -maxdepth 1 -name '*.hcf')
test "${#hcf_paths[@]}" -eq 1
run llvm-ir env "LD_LIBRARY_PATH=$acpp/lib:$acpp/lib/hipSYCL/llvm-to-backend" ACPP_DEBUG_LEVEL=3 \
  "$acpp/bin/hipSYCL/llvm-to-backend/llvm-to-clspv-tool" --ir --build-opt known-group-size-x=64 \
  --build-opt known-group-size-y=1 --build-opt known-group-size-z=1 \
  --build-opt spirv-dynamic-local-mem-allocation-size=0 --build-opt -max-pushconstant-size=128 \
  --build-opt -max-ubo-size=65536 "${hcf_paths[0]}" "$out/span_replay.backend.bc" llvm-ir.global
run llvm-dis "$llvm/llvm-dis" "$out/span_replay.backend.bc" -o "$out/span_replay.backend.ll"
mapfile -t entries < <(sed -n 's/^define spir_kernel void @"\([^"]*dispatch20ndrange[^"]*launch_span_replay[^"]*\)".*/\1/p' \
  "$out/span_replay.backend.ll")
test "${#entries[@]}" -eq 1
run llvm-extract "$llvm/llvm-extract" --recursive "--func=${entries[0]}" "$out/span_replay.backend.bc" \
  -o "$out/span_replay.logical.bc"
run logical "$clspv/clspv" -x=ir -spv-version=1.5 --arch=spir64 --use-native-builtins=tanh -long-vector -max-pushconstant-size=128 \
  -max-ubo-size=65536 "-o=$out/span_replay.logical.spv" "$out/span_replay.logical.bc"
run raw-val spirv-val --target-env vulkan1.2 "$out/span_replay.logical.spv"
run reflection "$clspv/clspv-reflection" --target-env spv1.5 "$out/span_replay.logical.spv" -o "$out/span_replay.reflection.csv"
run strip spirv-opt --strip-nonsemantic "$out/span_replay.logical.spv" -o "$out/span_replay.stripped.spv"
run rename python "$here/verify_shader.py" "$out"
run vulkan-val spirv-val --target-env vulkan1.2 "$out/span_replay.spv"
run disassembly spirv-dis "$out/span_replay.spv" -o "$out/span_replay.spvasm"
run prepare-recorder python "$here/prepare_recorder.py" "$repo" "$out"
run recorder "${CXX:-c++}" -std=c++23 -O3 -DNDEBUG -Wall -Wextra -Werror -Wno-missing-field-initializers \
  -isystem "$vulkan_prefix/include" "-I$out/include" "$recipe/span_replay_gpu.cpp" -lvulkan -o "$out/span_replay_gpu"
run receipt python "$here/record.py" "$out" "$fixture"
cat "$out/cpu.log" "$out/compare.log"
printf 'Shader Vulkan et reçu dans %s\n' "$out"
