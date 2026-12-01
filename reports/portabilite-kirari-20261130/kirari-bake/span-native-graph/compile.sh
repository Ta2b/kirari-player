#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 4 ]]; then
  echo 'usage : bash compile.sh SDK_SLANG KIRARI_BUILD DEPS SORTIE' >&2
  exit 2
fi
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$here/../../../.." && pwd)
sdk=$1
kirari=$2/src
deps=$3
out=$4
obj="$out/ingredients"
shaders="$obj/shaders"
mkdir -p "$shaders"
bash "$here/../span-native-conv/compile.sh" "$sdk" "$obj/stem" stem
bash "$here/../span-native-conv/compile.sh" "$sdk" "$obj/relu"
bash "$here/../span-native-conv/compile.sh" "$sdk" "$obj/gate" gate
bash "$here/../span-native-glue/compile.sh" "$sdk" "$obj/gate-cat"
bash "$here/../span-native-pixel/compile.sh" "$sdk" "$obj/pixel"
cp "$obj/stem/stem.spv" "$shaders/stem.spv"
cp "$obj/relu/c1-relu.spv" "$shaders/relu.spv"
cp "$obj/gate/c3-gate.spv" "$shaders/gate.spv"
cp "$obj/gate-cat/gate-cat-ncnn.spv" "$shaders/gate-cat.spv"
cp "$obj/pixel/planar/pixel.spv" "$shaders/pixel.spv"
c++ -std=c++23 -O2 -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Werror \
  -Wno-missing-field-initializers -I "$repo/src" -isystem "$deps/include" \
  -DVK_NO_PROTOTYPES -DSPDLOG_COMPILED_LIB -DSPDLOG_USE_STD_FORMAT \
  "$here/replay_vulkan.cpp" "$kirari/gpu/vulkan/compute/libkirari_vk_compute.a" \
  "$kirari/core/libkirari_core_log.a" "$kirari/core/libkirari_core_os.a" "$deps/lib/libspdlog.a" \
  -ldl -pthread -o "$out/span_native_vulkan"
