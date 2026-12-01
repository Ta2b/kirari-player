#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 4 ]]; then
  echo 'usage : bash build-replay.sh PAQUET_SCALAIRE KIRARI_BUILD DEPS SORTIE' >&2
  exit 2
fi
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$here/../../../.." && pwd)
scalar=$1
kirari=$2/src
deps=$3
out=$4
python3 -B "$here/prepare_shared.py" "$scalar" "$out"
c++ -std=c++23 -O2 -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Werror \
  -Wno-missing-field-initializers -I "$out" -I "$repo/src" -isystem "$deps/include" \
  -DVK_NO_PROTOTYPES -DSPDLOG_COMPILED_LIB -DSPDLOG_USE_STD_FORMAT \
  "$out/replay_experimental.cpp" "$kirari/gpu/vulkan/compute/libkirari_vk_compute.a" \
  "$kirari/core/libkirari_core_log.a" "$kirari/core/libkirari_core_os.a" "$deps/lib/libspdlog.a" \
  -ldl -pthread -o "$out/span_coop_shared_a_vulkan"
