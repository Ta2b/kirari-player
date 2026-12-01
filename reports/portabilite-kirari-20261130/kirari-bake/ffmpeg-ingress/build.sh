#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 6 || $# -gt 7 ]]; then
  echo 'usage : bash build.sh SDK_ASYNC SDK_NCNN KIRARI_BUILD DEPS SLANGC SORTIE [placebo]' >&2
  exit 2
fi
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$here/../../../.." && pwd)
async=$1
ncnn=$2
kirari=$3/src
deps=$4
slang=$5
out=$6
mkdir -p "$out"
compile_shader() {
  local source=$1 name=$2
  shift 2
  "$slang" "$here/$source.slang" "$@" -target spirv -profile spirv_1_3 -warnings-as-errors all -entry main \
    -o "$out/$name-raw.spv"
  # La réflexion NCNN reconnaît le nom du type de constantes poussées.
  spirv-dis --raw-id "$out/$name-raw.spv" -o "$out/$name-raw.spvasm"
  test "$(grep -c 'OpName .* "Shape_std430"$' "$out/$name-raw.spvasm")" -eq 1
  sed -e '/OpName .* "Shape_std430"$/s/"Shape_std430"/"parameter"/' \
    -e 's/OpCapability UniformAndStorageBuffer16BitAccess$/OpCapability StorageBuffer16BitAccess/' \
    -e '/OpName .* "narrow"$/d' -e '/^[[:space:]]*OpCapability Float16$/d' "$out/$name-raw.spvasm" > "$out/$name.spvasm"
  spirv-as --target-env spv1.3 --preserve-numeric-ids "$out/$name.spvasm" -o "$out/$name.spv"
  spirv-val --target-env vulkan1.1 "$out/$name.spv"
}
compile_shader nv12 nv12
probe_flags=()
probe_links=()
probe_libs=()
if [[ $# == 7 ]]; then
  [[ $7 == placebo ]] || exit 2
  compile_shader ring_rgb ring_rgb
  compile_shader nv12 p010 -DP010_PROFILE=1
  compile_shader ring_rgb ring_rgb_p010 -DP010_PROFILE=1
  c++ -std=c++23 -O2 -Wall -Wextra -Wpedantic -Werror -I "$root/src" -isystem "$deps/include" \
    -DVK_NO_PROTOTYPES -DSPDLOG_COMPILED_LIB -DSPDLOG_USE_STD_FORMAT -Wno-missing-field-initializers \
    -c "$here/../rife-capture-bridge/placebo_probe.cpp" -o "$out/placebo.o"
  probe_flags=(-DKIRARI_DECODE_PRESENT)
  probe_links=("$out/placebo.o" "$kirari/app/libkirari_app.a")
  probe_libs=(-lplacebo)
fi
c++ -std=c++23 -O2 -Wall -Wextra -Werror -I "$root/src" -isystem "$deps/include" \
  -DVK_NO_PROTOTYPES -DSPDLOG_COMPILED_LIB -DSPDLOG_USE_STD_FORMAT \
  -Wno-missing-field-initializers -c "$here/native.cpp" -o "$out/native.o"
c++ -std=c++23 -O2 -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Werror \
  -Wno-missing-field-initializers \
  -I "$root/src" -I "$async/include" -I "$async/include/ncnn" \
  -isystem "$ncnn/include" -isystem "$ncnn/include/ncnn" \
  "${probe_flags[@]}" "$here/probe.cpp" "$out/native.o" "${probe_links[@]}" "$kirari/gpu/vulkan/compute/libkirari_vk_compute.a" \
  "$kirari/media/libkirari_media.a" "$kirari/kernels/libkirari_kernels.a" \
  "$kirari/media/libkirari_cuda_driver.a" "$kirari/core/libkirari_core.a" \
  "$kirari/core/libkirari_core_log.a" "$deps/lib/libspdlog.a" "$kirari/core/libkirari_core_os.a" \
  -Wl,--disable-new-dtags -L "$deps/lib" -Wl,-rpath,"$deps/lib" \
  "${probe_libs[@]}" -lavfilter -lavformat -lavcodec -lswresample -lswscale -lavutil -lz -lva \
  -L "$async" -Wl,-rpath,"$async" -lncnn -ldl -pthread -o "$out/ffmpeg_ingress"
ffmpeg -v error -y -f lavfi -i testsrc2=size=192x144:rate=5 -frames:v 4 \
  -c:v libx264 -profile:v high -pix_fmt yuv420p -bf 0 -g 4 -threads 1 "$out/fixture.mkv"
ffmpeg -v error -y -hwaccel none -i "$out/fixture.mkv" -frames:v 2 -pix_fmt nv12 \
  -f rawvideo "$out/oracle.nv12"
"$out/ffmpeg_ingress" --preflight "$out/oracle.nv12" "$out/nv12.spv"
if [[ $# == 7 ]]; then
  "$out/ffmpeg_ingress" --placebo-preflight "$out/oracle.nv12" "$out/nv12.spv" "$out/ring_rgb.spv"
  ffmpeg -v error -y -i "$out/fixture.mkv" -map 0:v:0 -c:v copy \
    -bsf:v 'h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1:video_full_range_flag=0' \
    "$out/fixture-bt709.mkv"
  "$out/ffmpeg_ingress" --rgb-preflight "$out/oracle.nv12"
fi
