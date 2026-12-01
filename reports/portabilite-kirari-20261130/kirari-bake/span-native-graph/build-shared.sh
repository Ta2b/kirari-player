#!/usr/bin/env bash
# Contrats CPU uniquement. La sonde rejette l'absence de VkDevice avant d'appeler Vulkan.
set -euo pipefail
if [[ $# != 4 ]]; then
  echo 'usage : bash build-shared.sh KIRARI_BUILD DEPS PAQUET_CAPTURE SORTIE' >&2
  exit 2
fi
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$here/../../../.." && pwd)
kirari=$1/src
deps=$2
package=$3
out=$4
mkdir -p "$out"
cxx=${CXX:-c++}
flags=(-std=c++23 -O2 -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Werror
       -Wno-missing-field-initializers -I "$repo/src")
native=(-isystem "$deps/include" -DVK_NO_PROTOTYPES -DSPDLOG_COMPILED_LIB -DSPDLOG_USE_STD_FORMAT)
libs=("$kirari/gpu/vulkan/compute/libkirari_vk_compute.a" "$kirari/core/libkirari_core_log.a"
      "$kirari/core/libkirari_core_os.a" "$deps/lib/libspdlog.a" -ldl -pthread)
"$cxx" "${flags[@]}" "${native[@]}" -c "$here/shared_span.cpp" -o "$out/shared_span.o"
ar rcs "$out/libkirari_span_shared.a" "$out/shared_span.o"
"$cxx" "${flags[@]}" "$here/check_shared.cpp" "$out/libkirari_span_shared.a" "${libs[@]}" -o "$out/check_shared"
"$cxx" "${flags[@]}" "${native[@]}" "$here/replay_vulkan.cpp" "${libs[@]}" -o "$out/span_native_vulkan"
"$out/check_shared" "$package"
for profile in captured small small-unbanded; do "$out/span_native_vulkan" "$package" "$profile" --verify; done
