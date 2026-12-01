#!/usr/bin/env bash
# Compilation seule : aucun appel GPU, aucun lien avec TensorRT, aucun arbre produit.
set -euo pipefail
[[ $# == 1 && $1 == --cpu-only ]] || { echo "usage : bash prepare_sm89.sh --cpu-only" >&2; exit 64; }
kit=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(realpath -e "$kit/../../..")
base=6a7fe551b8b9d149272efc0d48335818050f08fb
cuda=/opt/cuda/targets/x86_64-linux
scratch=$(mktemp -d /tmp/kirari-span-alias-sm89.XXXXXX)
printf 'Build : %s\n' "$scratch"
git -C "$repo" archive "$base" src/gpu/cuda/backend src/gpu/span_fp8 src/gpu/ir src/kernels src/core \
  tools/bench/span_native/justesse_cpu.py tools/bench/qualite/fp32.py | tar -x -C "$scratch"
cd "$scratch"
export TMPDIR="$scratch"
printf '%s\n' "$base" > source.txt
{ nvcc --version; ptxas --version; c++ --version; cuobjdump --version; } > versions.txt
python3 -B "$kit/make_alias_bench_patch.py" . > bench.patch
git apply --check --whitespace=error bench.patch

compile() {
  local mode=$1
  local cmd=(nvcc -forward-unknown-to-host-compiler -O3 -DNDEBUG -std=c++20
    --generate-code=arch=compute_89,code=sm_89 -Xcompiler=-fPIC "-ffile-prefix-map=$scratch=."
    -DKIRARI_WITH_NVTX --expt-relaxed-constexpr -lineinfo -Xcudafe=--diag_suppress=177
    -Xcudafe=--diag_suppress=550 --ptxas-options=--verbose,--warn-on-spills -Werror=all-warnings
    -Xcompiler=-Wall,-Wextra -Isrc -c src/gpu/cuda/backend/span_native16.cu -o "$mode.o")
  printf '%q ' "${cmd[@]}" >> commands.txt
  printf '\n' >> commands.txt
  "${cmd[@]}" > "$mode.ptxas.log" 2>&1
  cuobjdump --gpu-architecture sm_89 --dump-resource-usage "$mode.o" |
    sed -E '/^ *Fatbin elf code:/d' > "$mode.resources"
  cuobjdump --gpu-architecture sm_89 --dump-sass "$mode.o" |
    awk '/Function *:/ { ++functions; print; next }
         /\/\*[[:xdigit:]]+\*\// || /\/\* 0x[[:xdigit:]]+ \*\// { ++instrs; print }
         END { if (!functions || !instrs) exit 1; printf "# %d fonctions, %d lignes SASS\n",functions,instrs }' |
    sha256sum > "$mode.sm89-sass.sha256"
}

compile A
git apply --whitespace=error bench.patch
compile B
cmp A.sm89-sass.sha256 B.sm89-sass.sha256
cmp A.resources B.resources
cmp <(sed '/Compile time =/d' A.ptxas.log) <(sed '/Compile time =/d' B.ptxas.log)
host=(c++ -std=c++23 -O3 -DNDEBUG -fPIC -fvisibility=hidden -fvisibility-inlines-hidden
  -fno-semantic-interposition -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion
  -Wnon-virtual-dtor -Wold-style-cast -Woverloaded-virtual -Wno-missing-field-initializers -Werror
  -DKIRARI_WITH_NVTX -DKIRARI_SPAN_FP16_KERNELS=1 -DKIRARI_SPAN_FP8_KERNELS=0 -Isrc
  -isystem "$cuda/include" -isystem "$cuda/include/cccl"
  src/gpu/cuda/backend/{span_fp8_net,span_fp8_ref_none,span_fp8_run}.cpp
  src/gpu/span_fp8/{package,onnx_weights}.cpp src/gpu/ir/{protobuf,onnx_reader,onnx_tensor,graph}.cpp
  src/kernels/ref/half.cpp B.o "-Wl,-rpath,$cuda/lib" -L"$cuda/lib" -lcudart -o kirari_span_fp8_run)
printf '%q ' "${host[@]}" >> commands.txt
printf '\n' >> commands.txt
"${host[@]}" >link.log 2>&1
sha256sum source.txt versions.txt bench.patch A.ptxas.log B.ptxas.log A.resources B.resources \
  A.sm89-sass.sha256 B.sm89-sass.sha256 kirari_span_fp8_run \
  tools/bench/span_native/justesse_cpu.py tools/bench/qualite/fp32.py > build.sha256
sha256sum --check --strict build.sha256
printf 'Banc prêt : %s/kirari_span_fp8_run\n' "$scratch"
