#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 5 ]]; then
  echo 'usage : bash build.sh SDK_ASYNC SDK_NCNN KIRARI_BUILD DEPS SORTIE' >&2
  exit 2
fi
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$here/../../../.." && pwd)
async=$1
ncnn=$2
kirari=$3/src
deps=$4
out=$5
mkdir -p "$out"
c++ -std=c++23 -O2 -Wall -Wextra -Werror -I "$root/src" -isystem "$deps/include" \
  -DVK_NO_PROTOTYPES -DSPDLOG_COMPILED_LIB -DSPDLOG_USE_STD_FORMAT \
  -Wno-missing-field-initializers -c "$here/native_context.cpp" -o "$out/native_context.o"
c++ -std=c++23 -O2 -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Werror \
  -Wno-missing-field-initializers \
  -I "$root/src" -I "$async/include" -I "$async/include/ncnn" \
  -isystem "$ncnn/include" -isystem "$ncnn/include/ncnn" \
  "$here/replay.cpp" "$out/native_context.o" \
  "$kirari/gpu/vulkan/compute/libkirari_vk_compute.a" "$kirari/core/libkirari_core_log.a" \
  "$kirari/core/libkirari_core_os.a" "$deps/lib/libspdlog.a" \
  -L "$async" -Wl,-rpath,"$async" -lncnn -ldl -pthread -o "$out/timeline_join"
"$out/timeline_join" --preflight
