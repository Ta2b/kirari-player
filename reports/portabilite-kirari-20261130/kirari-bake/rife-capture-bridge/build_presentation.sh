#!/usr/bin/env bash
# Compile la sonde de rendu avec NCNN asynchrone, sans initialiser le GPU.
set -euo pipefail
if [[ $# != 5 && ( $# != 6 || ( $6 != media && $6 != screen ) ) ]]; then
  echo 'usage : build_presentation.sh SORTIE NCNN_SDK NCNN_ASYNC KIRARI_BUILD DEPS [media|screen]' >&2
  exit 2
fi

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(git -C "$here" rev-parse --show-toplevel)
mkdir -p -- "$1"
out=$(realpath -- "$1")
sdk=$(realpath -- "$2")
async=$(realpath -- "$3")
kirari_build=$(realpath -- "$4")
kirari="$kirari_build/src"
deps=$(realpath -- "$5")
cxx=${CXX:-c++}
flags=(-std=c++23 -O2 -Wall -Wextra -Wpedantic -Werror -I "$repo/src")
native=(-Wno-missing-field-initializers -isystem "$deps/include"
        -DVK_NO_PROTOTYPES -DSPDLOG_COMPILED_LIB -DSPDLOG_USE_STD_FORMAT)
ncnn=(-isystem "$async/include" -isystem "$sdk/include" -isystem "$sdk/include/ncnn")
media_flags=()
media_objects=()
media_libs=()
if [[ ${6:-} == media || ${6:-} == screen ]]; then
  media_flags=(-DKIRARI_NCNN_MEDIA_PRESENT -Wno-missing-field-initializers)
  media_objects=("$out/native_ingress.o")
  media_libs=("$kirari/gpu/vulkan/backend/libkirari_vk_backend.a" "$kirari/kernels/libkirari_kernels.a"
              "$kirari/media/libkirari_cuda_driver.a" "$kirari/core/libkirari_core.a"
              -lavfilter -lavformat -lavcodec -lswresample -lswscale -lz -lva)
  "$cxx" "${flags[@]}" "${native[@]}" -c "$here/../ffmpeg-ingress/native.cpp" -o "$out/native_ingress.o"
fi
if [[ ${6:-} == screen ]]; then
  media_flags+=(-DKIRARI_NCNN_SCREEN_PRESENT -isystem "$deps/include")
  "$cxx" "${flags[@]}" "${native[@]}" -c "$here/../span-native-graph/shared_span.cpp" -o "$out/shared_span.o"
fi

"$cxx" "${flags[@]}" "${native[@]}" -c "$here/../kirari_context_probe.cpp" -o "$out/kirari_context_probe.o"
"$cxx" "${flags[@]}" "${native[@]}" -c "$here/placebo_probe.cpp" -o "$out/placebo_probe.o"
"$cxx" "${flags[@]}" "${ncnn[@]}" -c "$here/span-endpoints/span_endpoints.cpp" -o "$out/span_endpoints.o"
"$cxx" "${flags[@]}" "${ncnn[@]}" "${media_flags[@]}" -DKIRARI_NCNN_ASYNC_PRESENT \
  -c "$here/motion_replay.cpp" -o "$out/motion_replay.o"
if [[ ${6:-} == screen ]]; then
  python3 "$here/production-present/build.py" --build "$kirari_build" --out "$out" \
    --entry-object "$out/motion_replay.o" --extra-object "$out/span_endpoints.o" \
    --extra-object "$out/placebo_probe.o" --extra-object "$out/kirari_context_probe.o" \
    --extra-object "$out/native_ingress.o" --extra-object "$out/shared_span.o" \
    --extra-link="$kirari/gpu/vulkan/backend/libkirari_vk_backend.a" \
    --extra-link="$kirari/gpu/vulkan/compute/libkirari_vk_compute.a" \
    --extra-link="$kirari/kernels/libkirari_kernels.a" --extra-link="$kirari/core/libkirari_core.a" \
    --extra-link="-L$async" --extra-link="-Wl,-rpath,$async" --extra-link=-lncnn
  exit
fi
"$cxx" "$out/motion_replay.o" "$out/span_endpoints.o" "$out/placebo_probe.o" "$out/kirari_context_probe.o" \
  "${media_objects[@]}" -L "$async" -L "$deps/lib" \
  "$kirari/app/libkirari_app.a" "$kirari/gpu/vulkan/compute/libkirari_vk_compute.a" \
  "$kirari/media/libkirari_media.a" "${media_libs[@]}" "$kirari/core/libkirari_core_log.a" \
  "$kirari/core/libkirari_core_os.a" "$deps/lib/libspdlog.a" \
  -Wl,--disable-new-dtags -Wl,-rpath,"$async:$deps/lib" -lncnn -lplacebo -lavutil -ldl -pthread \
  -o "$out/motion_replay"
