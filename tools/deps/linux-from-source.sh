#!/usr/bin/env bash
# Builds the player's dependencies from their git repositories, at the commits pinned in DEPS below, into a
# local prefix.
#
# This is the source of the Linux dependencies of CI and of the Linux package, and that of development
# machines. vcpkg (vcpkg.json, ports/) only serves Windows: the versions of both are kept in step by hand, and
# tools/ci/check-deps-versions.sh refuses a drift for what DEPS pins. What comes from apt (dav1d, lcms2,
# shaderc, FriBidi, FreeType, HarfBuzz) follows the distribution, not vcpkg's baseline.
#
#   tools/deps/linux-from-source.sh [--core] <prefix> [work-folder]
#   KIRARI_DEPS_PREFIX=<prefix> cmake --preset linux-prefix
#
# --core only builds what core, kernels and their tests need.
set -euo pipefail

CORE_ONLY=0
if [[ "${1:-}" == "--core" ]]; then CORE_ONLY=1; shift; fi
PREFIX="$(realpath -m "${1:?usage: $0 <prefix> [work-folder]}")"
WORK="$(realpath -m "${2:-$PREFIX/../kirari-deps-src}")"
JOBS="$(nproc)"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"  # the repository: ports/ and its patches
mkdir -p "$PREFIX" "$WORK"
export PKG_CONFIG_PATH="$PREFIX/lib/pkgconfig:$PREFIX/lib/x86_64-linux-gnu/pkgconfig:$PREFIX/share/pkgconfig:${PKG_CONFIG_PATH:-}"
export LD_LIBRARY_PATH="$PREFIX/lib:$PREFIX/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export PATH="$PREFIX/bin:$PATH"

# name url reference commit (the full SHA the reference designated, checked after cloning)
# nv-codec-headers stays at the Video Codec SDK 13.0: NVENC refuses to open when the driver's API is older than
# the headers', and 13.1 asks for driver 610, where README.md announces 580 (13.0: 570). Its last revision and
# not 13.0.19.0: FFmpeg only copies NVDEC frames to page-locked host memory with the functions it added.
DEPS=(
  "vulkan-headers https://github.com/KhronosGroup/Vulkan-Headers v1.4.363 6802bb4733b63ed5efd3adb308a6c885ef180ea1"
  "tomlplusplus https://github.com/marzer/tomlplusplus v3.5.1 efd80e03356af65c7d4e61c56ffb326b34f8d0f4"
  "catch2 https://github.com/catchorg/Catch2 v3.16.1 08092139210881f01a34e60c5f2fd6afa0ea4024"
  "spdlog https://github.com/gabime/spdlog v1.17.0 79524ddd08a4ec981b7fea76afd08ee05f83755d"
  "imgui https://github.com/ocornut/imgui v1.93.0 c1aaac65e896a45f81f47a4d68f9959e0f86c859"
  "nv-codec-headers https://github.com/FFmpeg/nv-codec-headers n13.0.19.1 88fee5c37318c991a8762d423530f91681e32e3a"
  "ffmpeg https://github.com/FFmpeg/FFmpeg n9.1 74e4393595cf2b5857f0da925c4e0dd74ea306e5"
  "sdl3 https://github.com/libsdl-org/SDL release-3.4.20 f00dc919ca35b9756316e86c4777392de442f9b2"
  "libplacebo https://github.com/haasn/libplacebo v7.387.0 275f7dea27924cdd34ab2e6c20e448b6bc4fab65"
  "libunibreak https://github.com/adah1972/libunibreak libunibreak_8_0_1 ff24f284a567a006c183b3507b6c650d6ec68b94"
  "libass https://github.com/libass/libass 0.17.5 4a05d8127f525943ebf45fdc6497c9e665947f0d"
)

fetch() {  # nom url ref commit
  local dir="$WORK/$1"
  # Already at this commit: nothing to do. Otherwise (version changed), cloned again. The full commit, not the
  # tag, which a repository can move; GitHub serves a commit by its SHA.
  [[ -d "$dir/.git" && "$(git -C "$dir" rev-parse HEAD)" == "$4" ]] && return
  rm -rf "${dir:?}"
  git init -q "$dir"
  git -C "$dir" fetch -q --depth 1 "$2" "$4"
  git -C "$dir" checkout -q FETCH_HEAD
  [[ "$(git -C "$dir" rev-parse HEAD)" == "$4" ]] || { echo "$1: HEAD is not $4" >&2; exit 1; }
}

# The clone of a DEPS dependency, taken only when it is built: an already complete prefix (CI cache) clones
# nothing again.
fetch_dep() {  # nom
  local entry name url ref commit
  for entry in "${DEPS[@]}"; do
    read -r name url ref commit <<<"$entry"
    if [[ "$name" == "$1" ]]; then
      echo "== $name $ref"
      fetch "$name" "$url" "$ref" "$commit"
      return
    fi
  done
  echo "$1: not in DEPS" >&2
  exit 1
}

# A dependency is up to date when its marker carries its signature: its reference, its options and the
# reference of what it compiles from another one. Changing a version or an option rebuilds that dependency
# alone; the CI cache, restored even from an older version of the script, keeps the others.
ref_of() {  # name: its reference in DEPS (macOS's bash 3: no associative array)
  local entry name url ref commit
  for entry in "${DEPS[@]}"; do
    read -r name url ref commit <<<"$entry"
    if [[ "$name" == "$1" ]]; then echo "$ref"; return; fi
  done
}
# Every signature also carries the compiler: a cached prefix built by another GCC is redone. system_libs gives
# the version of the system libraries a dependency links (dav1d, shaderc, lcms2…): when the runner image or
# the distribution bumps them, the dependency is relinked instead of keeping the old one.
COMPILER="$("${CC:-cc}" -dumpfullversion 2>/dev/null || echo unknown)"
system_libs() {  # modules pkg-config...
  local module out=""
  for module in "$@"; do out+=" $module=$(pkg-config --modversion "$module" 2>/dev/null || echo absent)"; done
  echo "$out"
}
done_marker() { [[ -f "$PREFIX/.built-$1" && "$(<"$PREFIX/.built-$1")" == "$2 cc $COMPILER" ]]; }
mark() { printf '%s\n' "$2 cc $COMPILER" >"$PREFIX/.built-$1"; }

# Resets the clone of a dependency built in the tree (FFmpeg, libass, libunibreak, libplacebo) to its commit,
# without leftovers of an older patch or configuration: when its signature changes (patch rewritten, option
# modified), a machine's work folder otherwise keeps the old patch applied, `git apply` of the new one fails
# and `set -e` leaves the prefix half updated. -ff also removes nested repositories.
pristine() {  # nom
  git -C "$WORK/$1" reset --hard -q
  git -C "$WORK/$1" clean -ffdxq
}

cmake_dep() {  # nom [options...]
  local name="$1"; shift
  local signature
  signature="$(ref_of "$name") $*"
  done_marker "$name" "$signature" && return
  fetch_dep "$name"
  cmake -S "$WORK/$name" -B "$WORK/$name/_build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$PREFIX" -DCMAKE_PREFIX_PATH="$PREFIX" "$@"
  cmake --build "$WORK/$name/_build" -j "$JOBS"
  cmake --install "$WORK/$name/_build"
  mark "$name" "$signature"
}

cmake_dep tomlplusplus -DTOMLPLUSPLUS_BUILD_TESTS=OFF -DTOMLPLUSPLUS_BUILD_EXAMPLES=OFF
cmake_dep catch2 -DCATCH_INSTALL_DOCS=OFF -DCATCH_INSTALL_EXTRAS=ON
cmake_dep spdlog -DSPDLOG_USE_STD_FORMAT=ON -DSPDLOG_BUILD_SHARED=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON
if (( CORE_ONLY )); then
  echo "Core dependencies ready in $PREFIX"
  exit 0
fi

cmake_dep vulkan-headers
# SDL3 picks its audio and video backends from the system libraries it finds: their versions enter the
# signature through an option that changes nothing else, so that installing one (PipeWire) rebuilds SDL3
# instead of keeping a prefix without that backend.
cmake_dep sdl3 -DSDL_TESTS=OFF -DSDL_EXAMPLES=OFF \
  "-DKIRARI_SYSTEM_LIBS=$(system_libs libpipewire-0.3 libpulse alsa wayland-client libdecor-0 xkbcommon x11 dbus-1 libudev | tr ' ' ',')"

# imgui has no build system: its sources are installed, which cmake/Dependencies.cmake compiles, without a
# backend (the player calls none).
if ! done_marker imgui "$(ref_of imgui) sans-backends"; then
  fetch_dep imgui
  rm -rf "$PREFIX/share/imgui"
  mkdir -p "$PREFIX/share/imgui"
  cp "$WORK/imgui/"*.h "$WORK/imgui/"*.cpp "$PREFIX/share/imgui/"
  # The FreeType loader: stb_truetype does not read OpenType fonts with CFF2 outlines (Fedora's variable Noto
  # Sans CJK).
  mkdir -p "$PREFIX/share/imgui/misc/freetype"
  cp "$WORK/imgui/misc/freetype/"imgui_freetype.* "$PREFIX/share/imgui/misc/freetype/"
  mark imgui "$(ref_of imgui) sans-backends"
fi

if ! done_marker nv-codec-headers "$(ref_of nv-codec-headers)"; then
  fetch_dep nv-codec-headers
  make -C "$WORK/nv-codec-headers" PREFIX="$PREFIX" install
  mark nv-codec-headers "$(ref_of nv-codec-headers)"
fi

# FFmpeg as shared LGPL, like vcpkg's dynamic triplet. VA-API needs libva's headers (libva-dev, libva-devel);
# the system's libva is used at run time. Without bzip2: it only serves bzip2-compressed MKV tracks, and its
# library does not have the same name everywhere (libbz2.so.1.0 on Debian and Ubuntu, libbz2.so.1 on Fedora:
# package-linux.sh). Without autodetection, like the vcpkg port (--disable-autodetect): only the options
# written here go into the libraries, not what the build machine has installed (lzma, alsa, xcb…). A component
# left out this way is not reported: check-production-package.py refuses a libavcodec without the NVENC
# encoders. libdrm stays wanted (DRM-PRIME export from VA-API to Vulkan, libdrm-dev in APT_PLAYER). zlib is
# requested on both sides: it opens Matroska tracks whose headers are compressed (ContentCompression).
FFMPEG_OPTS=(--prefix="$PREFIX" --enable-shared --disable-static
  --disable-programs --disable-doc --disable-debug --disable-autodetect --disable-bzlib --enable-zlib
  --enable-ffnvcodec --enable-nvdec --enable-cuvid --enable-nvenc
  --enable-vulkan --enable-vaapi --enable-libdrm --enable-libdav1d --enable-libsvtav1
  --extra-cflags="-I$PREFIX/include" --extra-ldflags="-L$PREFIX/lib")
signature="$(ref_of ffmpeg) ${FFMPEG_OPTS[*]} nv-codec-headers $(ref_of nv-codec-headers)$(system_libs dav1d SvtAv1Enc libva)"
if ! done_marker ffmpeg "$signature"; then
  fetch_dep ffmpeg
  pristine ffmpeg
  (cd "$WORK/ffmpeg" && ./configure "${FFMPEG_OPTS[@]}" && make -j "$JOBS" && make install)
  mark ffmpeg "$signature"
fi

# The same options as the vcpkg port (ports/libplacebo/portfile.cmake), pinned: left on "auto", they followed
# what the machine had installed (glslang, xxhash, libunwind, libdovi), and a machine's libplacebo was not the
# package's. One intended difference: vk-proc-addr stays on here, the render tests open Vulkan through
# libplacebo's loader (without it they all skip, "no Vulkan device").
PLACEBO_OPTS=(--prefix="$PREFIX" --libdir=lib
  --buildtype=release -Dvulkan=enabled -Dvk-proc-addr=enabled -Dshaderc=enabled -Dglslang=disabled
  -Dlcms=enabled -Dopengl=disabled -Dd3d11=disabled -Dlibdovi=disabled -Dunwind=disabled
  -Dxxhash=disabled -Ddemos=false -Dtests=false
  -Dvulkan-registry="$PREFIX/share/vulkan/registry/vk.xml" -Dc_args="-I$PREFIX/include")
# The Vulkan headers and registry come from vulkan-headers, as on Windows: libplacebo's
# 3rdparty/Vulkan-Headers submodule, if initialised, comes first and forces its own vk.xml (meson.build of
# src/vulkan: "Prefer our Vulkan headers"), of another version than the presentation patch's. Only the three
# submodules the Windows port takes are therefore initialised, and -I puts the prefix's headers before the
# system's. Another vulkan-headers version rebuilds libplacebo (its version enters the signature). The
# presentation patch, the same as the vcpkg port's: its sum enters the signature.
placebo_patch="$ROOT/ports/libplacebo/0001-kirari-present-timing.patch"
signature="$(ref_of libplacebo) ${PLACEBO_OPTS[*]} vulkan-headers $(ref_of vulkan-headers) $(sha256sum "$placebo_patch" | cut -c1-16)$(system_libs shaderc lcms2)"
if ! done_marker libplacebo "$signature"; then
  fetch_dep libplacebo
  pristine libplacebo
  # A clone kept from before this setting may have the Vulkan headers submodule: it would make it preferred
  # over the prefix's.
  git -C "$WORK/libplacebo" submodule deinit -f -q -- 3rdparty/Vulkan-Headers 2>/dev/null || true
  rm -rf "$WORK/libplacebo/3rdparty/Vulkan-Headers/include" "$WORK/libplacebo/3rdparty/Vulkan-Headers/registry"
  git -C "$WORK/libplacebo" submodule update --init --depth 1 -q 3rdparty/jinja 3rdparty/markupsafe 3rdparty/fast_float
  git -C "$WORK/libplacebo" apply "$placebo_patch"
  rm -rf "$WORK/libplacebo/_build"
  meson setup "$WORK/libplacebo/_build" "$WORK/libplacebo" "${PLACEBO_OPTS[@]}"
  # No compilation must read a submodule's headers: the presentation patch is written for vulkan-headers'.
  if grep -q '3rdparty/Vulkan-Headers' "$WORK/libplacebo/_build/compile_commands.json"; then
    echo "libplacebo: built with the headers of 3rdparty/Vulkan-Headers instead of those of $PREFIX" >&2
    exit 1
  fi
  meson compile -C "$WORK/libplacebo/_build"
  meson install -C "$WORK/libplacebo/_build"
  mark libplacebo "$signature"
fi

# Line breaking according to Unicode (UAX #14), which libass takes from libunibreak.
if ! done_marker libunibreak "$(ref_of libunibreak)"; then
  fetch_dep libunibreak
  pristine libunibreak
  (cd "$WORK/libunibreak" && ./autogen.sh && ./configure --prefix="$PREFIX" --disable-static \
    && make -j "$JOBS" && make install)
  mark libunibreak "$(ref_of libunibreak)"
fi

# Upstream libass, plus multithreaded rendering (ports/libass/multithreaded-rendering.patch, the same as the
# vcpkg port's), applied once on the clone. Assembler, libunibreak and threads required: without them,
# configure goes ahead with a mere warning, and subtitle rendering loses its SIMD routines, Unicode line
# breaking or its threads.
LIBASS_PATCH="$ROOT/ports/libass/multithreaded-rendering.patch"
# KIRARI_LIBASS_CFLAGS: the compile options of libass alone, to instrument it ("-fsanitize=thread -g -O1" in
# ci.yml's TSan job, "-fsanitize=address -g -O1" in the fuzz campaign). Without them, the patch's
# multithreaded code, which reads ASS scripts from outside, escaped TSan and ASan: the player's
# instrumentation stops at the library's boundary. They enter the signature: a cached prefix built otherwise
# is redone.
# KIRARI_LIBASS_CC: the compiler of libass alone, instead of CC. A program and its libraries share one sanitizer
# runtime: the fuzz targets, linked by clang-20, stop at start-up on a libass instrumented by gcc ("linked
# against incompatible ASan runtimes").
LIBASS_CFLAGS="${KIRARI_LIBASS_CFLAGS:--O2 -g}"
LIBASS_CC="${KIRARI_LIBASS_CC:-}"
signature="$(ref_of libass) $(sha256sum "$LIBASS_PATCH" | cut -c1-16) asm libunibreak threads cflags $LIBASS_CFLAGS${LIBASS_CC:+ by $LIBASS_CC} $(ref_of libunibreak)$(system_libs freetype2 fribidi harfbuzz fontconfig)"
if ! done_marker libass "$signature"; then
  fetch_dep libass
  pristine libass
  git -C "$WORK/libass" apply "$LIBASS_PATCH"
  (cd "$WORK/libass" && ./autogen.sh && ./configure --prefix="$PREFIX" --disable-static \
    --enable-asm --enable-libunibreak --enable-threads ${LIBASS_CC:+CC="$LIBASS_CC"} CFLAGS="$LIBASS_CFLAGS" && make -j "$JOBS" && make install)
  mark libass "$signature"
fi

# The licence texts of what the Linux package ships or links statically, in share/licenses/<name>
# (package-linux.sh copies them into the archive): LGPL for FFmpeg and libplacebo, the copyright notices of
# the ISC, zlib and MIT libraries. A prefix restored from a cache without them, or with those of another version
# (.licence-<name>), clones the sources again for their texts only.
LICENCES=(
  "ffmpeg LICENSE.md COPYING.LGPLv2.1"
  "libplacebo LICENSE"
  "libass COPYING"
  "libunibreak LICENCE"
  "sdl3 LICENSE.txt"
  "spdlog LICENSE"
  "tomlplusplus LICENSE"
  "imgui LICENSE.txt"
)
for entry in "${LICENCES[@]}"; do
  read -r name files <<<"$entry"
  texts="$(ref_of "$name") $files"
  [[ -d "$PREFIX/share/licenses/$name" && "$(cat "$PREFIX/.licence-$name" 2>/dev/null)" == "$texts" ]] && continue
  fetch_dep "$name"
  rm -rf "$PREFIX/share/licenses/$name" "$PREFIX/share/licenses/$name.part"
  mkdir -p "$PREFIX/share/licenses/$name.part"
  for file in $files; do cp "$WORK/$name/$file" "$PREFIX/share/licenses/$name.part/"; done
  mv "$PREFIX/share/licenses/$name.part" "$PREFIX/share/licenses/$name"
  printf '%s\n' "$texts" > "$PREFIX/.licence-$name"
done

echo "Dependencies ready in $PREFIX"
