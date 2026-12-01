#!/usr/bin/env bash
# Rejoue compilation et vérification CPU. Aucun lancement GPU.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$root/../../../.." && pwd)
scenario=${1:-reference}
case "$scenario" in
  reference) group_x=64; shared_bytes=0; basename=convolution ;;
  manual-rife) group_x=128; shared_bytes=32768; basename=rife-tile ;;
  *) printf 'Usage : %s [reference|manual-rife]\n' "$0" >&2; exit 2 ;;
esac
out="$root/$scenario"
logs="$out/replayed"
mkdir -p "$logs"
cd "$repo"
ulimit -c 0

build="$repo/build/chantier-nvidia"
pool="$build/portable-syclomatic-pool-20261130"
install="$build/portable-adaptivecpp-vulkan-source-v1/install-vulkan-ce-v1"
clspv="$build/portable-toolchains-v1/clspv-ce-20261124/clspv-main-20261124/bin/clspv"
dpcpp="$build/portable-toolchains-v1/dpcpp/bin/icpx"
acpp_flags=(--acpp-targets=generic -O2 -ffp-contract=off -std=c++20)
clspv_flags=(-x=ir -spv-version=1.5 --arch=spir64 -long-vector -max-pushconstant-size=128 -max-ubo-size=65536)
backend_opts=(--build-opt "known-group-size-x=$group_x" --build-opt known-group-size-y=1
              --build-opt known-group-size-z=1 --build-opt "spirv-dynamic-local-mem-allocation-size=$shared_bytes"
              --build-opt -max-pushconstant-size=128 --build-opt -max-ubo-size=65536)

run() {
  local name=$1 rc=0
  shift
  printf '%q ' "$@" >"$logs/$name.command"
  printf '\n' >>"$logs/$name.command"
  "$@" >"$logs/$name.log" 2>&1 || rc=$?
  printf '%s\n' "$rc" >"$logs/$name.exit"
  if ((rc != 0)); then
    tail -n 25 "$logs/$name.log" >&2
    return "$rc"
  fi
}

export ACPP_VISIBILITY_MASK=omp OMP_NUM_THREADS=2
export ACPP_APPDB_DIR="$out/appdb-cpu"
if [[ $scenario == reference ]]; then
  overlay="$build/upgrade-11.5-20261130/span-vertical-port/syclomatic/curand-headers"
  onnx_python=${KIRARI_ONNX_PYTHON:-/home/ta2b/.local/share/kirari-nvidia-tools/venv/bin/python}
  run dpct "$pool/tool/bin/dpct" --no-dpcpp-extensions=all "--in-root=$out/input"     "--out-root=$out/generated-v2" "--cuda-include-path=$pool/cuda12/include"     "$out/input/convolution.cu" -- -std=c++20 -nocudalib -I "$overlay"
  run adapt python "$out/adapt.py"
  run nvcc /opt/cuda/bin/nvcc -std=c++20 -O2 --fmad=false -arch=sm_89 -Xptxas=-v,--warn-on-spills     -c "$out/input/convolution.cu" -o "$logs/convolution.cuda.o"
  run dpcpp "$dpcpp" -fsycl -O2 -ffp-contract=off -std=c++20 -I "$pool/tool/include"     -c "$out/generated-v2/convolution.dp.cpp" -o "$logs/convolution.dpcpp.o"
  run acpp "$install/bin/acpp" "${acpp_flags[@]}" "$out/cpu_runner.cpp" -o "$out/cpu_runner"
  run verify "$onnx_python" "$out/verify.py"
  executable="$out/cpu_runner"
else
  run extract python "$out/extract.py"
  run nvcc /opt/cuda/bin/nvcc -std=c++20 -O2 --fmad=false -arch=sm_89 -Xptxas=-v,--warn-on-spills     -I "$repo/src" -c "$out/native.cu" -o "$logs/native.o"
  run sass /opt/cuda/bin/cuobjdump --dump-sass "$logs/native.o"
  run acpp "$install/bin/acpp" "${acpp_flags[@]}" "$out/probe.cpp" -o "$logs/probe"
  executable="$logs/probe"
fi

hcf_dir=$(mktemp -d "$logs/hcf.XXXXXX")
run cpu env "ACPP_HCF_DUMP_DIRECTORY=$hcf_dir" "$executable" </dev/null
mapfile -t hcf_paths < <(find "$hcf_dir" -maxdepth 1 -name '*.hcf')
test "${#hcf_paths[@]}" -eq 1
hcf=${hcf_paths[0]}
clspv_tool="$install/bin/hipSYCL/llvm-to-backend/llvm-to-clspv-tool"
backend_env=("LD_LIBRARY_PATH=$install/lib:$install/lib/hipSYCL/llvm-to-backend" ACPP_DEBUG_LEVEL=3)
run physical env "${backend_env[@]}" "$clspv_tool" "${backend_opts[@]}"   "$hcf" "$logs/$basename.vulkan.spv" llvm-ir.global
run spirv-val-physical spirv-val --target-env vulkan1.2 "$logs/$basename.vulkan.spv"
run llvm-ir env "${backend_env[@]}" "$clspv_tool" --ir "${backend_opts[@]}"   "$hcf" "$logs/$basename.backend.bc" llvm-ir.global
logical_ir="$logs/$basename.backend.bc"
if [[ $scenario == reference ]]; then
  run llvm-dis /usr/lib/llvm20/bin/llvm-dis "$logical_ir" -o "$logs/$basename.backend.ll"
  entry=$(sed -n 's/^define spir_kernel void @"\([^"]*dispatch20ndrange[^"]*\)".*/\1/p' "$logs/$basename.backend.ll")
  run llvm-extract /usr/lib/llvm20/bin/llvm-extract --recursive "--func=$entry"     "$logical_ir" -o "$logs/$basename.normal.bc"
  logical_ir="$logs/$basename.normal.bc"
fi
run logical "$clspv" "${clspv_flags[@]}" "-o=$logs/$basename.logical.spv" "$logical_ir"
run spirv-val-logical spirv-val --target-env vulkan1.2 "$logs/$basename.logical.spv"
if [[ $scenario == reference ]]; then
  run rename python "$out/normalize_entry.py" "$logs/$basename.logical.spv"     "$logs/$basename.logical-main.spv" --reflection-name
  run spirv-val-main spirv-val --target-env vulkan1.2 "$logs/$basename.logical-main.spv"
fi
printf 'Journaux et shaders : %s\n' "$logs"
