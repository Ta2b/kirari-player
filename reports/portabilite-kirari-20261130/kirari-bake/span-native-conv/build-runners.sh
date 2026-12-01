#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 4 || $# -gt 6 ]]; then
  echo 'usage : bash build-runners.sh SDK_NCNN KIRARI_BUILD DEPS SORTIE [stem|gate SOURCE_CUDA_ARCHIVEE]' >&2
  exit 2
fi
dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$dir/../../../.." && pwd)
ncnn=$1
kirari=$2/src
deps=$3
out=$4
shader=c1-relu
defines=()
archive="$repo/src"
cases=(dyadic real real-masked-band)
case ${5:-} in
  '') ;;
  stem)
    [[ $# == 5 ]] || exit 2
    shader=stem
    defines=(-DSPAN_STEM)
    ;;
  gate)
    [[ $# == 6 ]] || exit 2
    shader=c3-gate
    defines=(-DSPAN_GATE)
    archive=$6
    cases=(dyadic block-{1,2,3,4,5,6,7} block-7-masked-band)
    ;;
  *) exit 2 ;;
esac
mkdir -p "$out"
nvcc "${defines[@]}" -std=c++20 -O3 -arch=sm_89 -Werror all-warnings -Xcompiler=-Wall,-Wextra,-Werror -Xptxas=-v \
  -I "$archive" "$dir/replay_cuda.cu" -o "$out/replay_cuda" > "$out/ptxas.log" 2>&1
c++ -std=c++23 -O2 -Wall -Wextra -Werror -I "$repo/src" -isystem "$deps/include" \
  -DVK_NO_PROTOTYPES -DSPDLOG_COMPILED_LIB -DSPDLOG_USE_STD_FORMAT -Wno-missing-field-initializers \
  -c "$dir/../kirari_context_probe.cpp" -o "$out/context.o"
c++ "${defines[@]}" -std=c++23 -O2 -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Werror \
  -I "$repo/src" -isystem "$ncnn/include" "$dir/replay_vulkan.cpp" \
  "$out/context.o" "$kirari/gpu/vulkan/compute/libkirari_vk_compute.a" \
  "$kirari/core/libkirari_core_log.a" "$kirari/core/libkirari_core_os.a" "$deps/lib/libspdlog.a" \
  -L "$ncnn/lib" -Wl,-rpath,"$ncnn/lib" -lncnn -ldl -pthread -o "$out/replay_vulkan"
for case in "${cases[@]}"; do
  "$out/replay_cuda" "$out/fixtures/$case" --verify-pack
  "$out/replay_vulkan" "$out/$shader.spv" "$out/fixtures/$case" --verify-spv
done
