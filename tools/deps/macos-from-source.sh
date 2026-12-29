#!/usr/bin/env bash
# The player's dependencies on macOS (Apple Silicon), in a local prefix: Homebrew's system libraries
# (shaderc, dav1d, freetype…), then those whose version the player pins (FFmpeg,
# SDL3, libplacebo, libass, KosmicKrisp…), built from their repositories at the same references as linux-from-source.sh.
#
#   tools/deps/macos-from-source.sh [--locked] <prefix> [work-folder]
#   KIRARI_DEPS_PREFIX=<prefix> cmake --preset macos-release
set -euo pipefail

LOCKED=0
if [[ "${1:-}" == "--locked" ]]; then LOCKED=1; shift; fi
PREFIX="$(cd "$(dirname "${1:?usage: $0 [--locked] <prefix> [work-folder]}")" && pwd)/$(basename "$1")"
WORK="${2:-$PREFIX/../kirari-deps-src}"
JOBS="$(sysctl -n hw.ncpu)"
mkdir -p "$PREFIX" "$WORK"
WORK="$(cd "$WORK" && pwd)"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"  # the repository: ports/ and its patches

# Build tools, then the libraries the package copies (dylibbundler). Homebrew only serves one version of each
# formula: the package's are recorded in BREW_LOCK and compared after installation. --locked
# (release-macos.yml) refuses a drift; without it, a drift is only shown, CI stays green until the record is
# updated. Homebrew checks each bottle's hash itself. The
# Vulkan driver and loader do not come from Homebrew: pinned below. KosmicKrisp's build takes LLVM, libclc and
# the SPIR-V translator, which the driver does not need once built.
BREW_TOOLS=(ninja meson pkgconf nasm autoconf automake libtool cmake bison llvm libclc spirv-llvm-translator)
BREW_LOCK=(
  "shaderc 2026.5" "glslang 16.7.0" "spirv-tools 1.4.370.0" "dav1d 1.6.0" "svt-av1 4.3.0" "little-cms2 2.20"
  "freetype 2.15.0" "fribidi 1.0.18" "harfbuzz 15.2.0" "fontconfig 2.19.0"
)
brew_libs=()
for entry in "${BREW_LOCK[@]}"; do brew_libs+=("${entry%% *}"); done
# The runner image's index can lag behind the record (0.10.1: harfbuzz 15.0.0 against 15.1.0): update it
# first.
brew update --quiet
brew install --quiet "${BREW_TOOLS[@]}" "${brew_libs[@]}"
# A formula already in the runner image is not updated by brew install (0.10.0: the image's harfbuzz 15.0.0
# against the recorded 15.1.0): the same as the Homebrew repository's, the recorded one.
brew upgrade --quiet "${brew_libs[@]}"
BREW="$(brew --prefix)"
drift=0
for entry in "${BREW_LOCK[@]}"; do
  read -r formula want <<<"$entry"
  # brew upgrade keeps the old version alongside ("harfbuzz 15.0.0_1 15.1.0"): the most recent counts.
  got="$(brew list --versions "$formula" | tr ' ' '\n' | tail -n +2 | sort -V | tail -1)"
  got="${got%_*}"  # "2.15.0_1": the formula's revision, same source
  if [[ "$got" != "$want" ]]; then
    echo "Homebrew: $formula $got, recorded $want (BREW_LOCK of $0)" >&2
    drift=1
  fi
done
if (( drift && LOCKED )); then exit 1; fi

export PKG_CONFIG_PATH="$PREFIX/lib/pkgconfig:$PREFIX/share/pkgconfig:$BREW/lib/pkgconfig:${PKG_CONFIG_PATH:-}"
export PATH="$PREFIX/bin:$PATH"
export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-26.0}"  # Metal 4, which KosmicKrisp needs

# name url reference commit: those of linux-from-source.sh, without nv-codec-headers (no NVDEC).
DEPS=(
  "vulkan-headers https://github.com/KhronosGroup/Vulkan-Headers v1.4.363 6802bb4733b63ed5efd3adb308a6c885ef180ea1"
  "vulkan-loader https://github.com/KhronosGroup/Vulkan-Loader v1.4.363 9e9518d2cf00054a220ae1a40f4406804b420ef5"
  "tomlplusplus https://github.com/marzer/tomlplusplus v3.5.1 efd80e03356af65c7d4e61c56ffb326b34f8d0f4"
  "catch2 https://github.com/catchorg/Catch2 v3.16.1 08092139210881f01a34e60c5f2fd6afa0ea4024"
  "spdlog https://github.com/gabime/spdlog v1.17.0 79524ddd08a4ec981b7fea76afd08ee05f83755d"
  "nanobench https://github.com/martinus/nanobench v4.6.0 b709728dba4df0356d467abfb0ba20781a8031c0"
  "imgui https://github.com/ocornut/imgui v1.93.0 c1aaac65e896a45f81f47a4d68f9959e0f86c859"
  "ffmpeg https://github.com/FFmpeg/FFmpeg n9.1 74e4393595cf2b5857f0da925c4e0dd74ea306e5"
  "sdl3 https://github.com/libsdl-org/SDL release-3.4.20 f00dc919ca35b9756316e86c4777392de442f9b2"
  "libplacebo https://github.com/haasn/libplacebo v7.387.0 275f7dea27924cdd34ab2e6c20e448b6bc4fab65"
  "libunibreak https://github.com/adah1972/libunibreak libunibreak_8_0_1 ff24f284a567a006c183b3507b6c650d6ec68b94"
  "libass https://github.com/libass/libass 0.17.5 4a05d8127f525943ebf45fdc6497c9e665947f0d"
  "mesa https://gitlab.freedesktop.org/mesa/mesa.git mesa-26.3.3 fdf425f62482414d8de33b623f2519819b5cb6a0"
)

fetch() {  # nom url ref commit
  local dir="$WORK/$1"
  # Already at this commit: nothing to do. Otherwise (version changed), cloned again. The full commit, not the
  # tag, which a repository can move; GitHub and GitLab serve a commit by its SHA.
  [[ -d "$dir/.git" && "$(git -C "$dir" rev-parse HEAD)" == "$4" ]] && return
  rm -rf "${dir:?}"
  git init -q "$dir"
  git -C "$dir" fetch -q --depth 1 "$2" "$4"
  git -C "$dir" checkout -q FETCH_HEAD
  [[ "$(git -C "$dir" rev-parse HEAD)" == "$4" ]] || { echo "$1: HEAD is not $4" >&2; exit 1; }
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
done_marker() { [[ -f "$PREFIX/.built-$1" && "$(<"$PREFIX/.built-$1")" == "$2" ]]; }
mark() { printf '%s\n' "$2" >"$PREFIX/.built-$1"; }

cmake_dep() {  # nom [options...]
  local name="$1"; shift
  local signature
  signature="$(ref_of "$name") $* macos $MACOSX_DEPLOYMENT_TARGET"
  done_marker "$name" "$signature" && return
  cmake -S "$WORK/$name" -B "$WORK/$name/_build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$PREFIX" -DCMAKE_PREFIX_PATH="$PREFIX" \
    -DCMAKE_OSX_DEPLOYMENT_TARGET="$MACOSX_DEPLOYMENT_TARGET" -DCMAKE_INSTALL_NAME_DIR="$PREFIX/lib" "$@"
  cmake --build "$WORK/$name/_build" -j "$JOBS"
  cmake --install "$WORK/$name/_build"
  mark "$name" "$signature"
}

for entry in "${DEPS[@]}"; do
  read -r name url ref commit <<<"$entry"
  echo "== $name $ref"
  fetch "$name" "$url" "$ref" "$commit"
done

cmake_dep tomlplusplus -DTOMLPLUSPLUS_BUILD_TESTS=OFF -DTOMLPLUSPLUS_BUILD_EXAMPLES=OFF
# Catch2 in C++17 at least, like the tests: AppleClang compiles Catch2 in C++14 by default, and the library
# then lacks the StringMakers for std::string_view and std::byte they call.
cmake_dep catch2 -DCATCH_INSTALL_DOCS=OFF -DCATCH_INSTALL_EXTRAS=ON -DCMAKE_CXX_STANDARD=17
cmake_dep spdlog -DSPDLOG_USE_STD_FORMAT=ON -DSPDLOG_BUILD_SHARED=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON
cmake_dep vulkan-headers
cmake_dep vulkan-loader -DBUILD_TESTS=OFF

# KosmicKrisp, Mesa's Vulkan driver above Metal 4 (https://docs.mesa3d.org/drivers/kosmickrisp.html): the driver
# alone, without OpenGL. Its ICD manifest goes into share/vulkan/icd.d, where the prefix's loader finds it; the
# package writes its own. The patches of tools/deps/mesa say what each one fixes; tools/vk/kosmickrisp_null.sh
# checks them against our shaders without a Mac.
MESA_OPTS=(--prefix="$PREFIX" --libdir=lib --buildtype=release -Db_ndebug=true --prefer-static
  -Dplatforms=macos -Dvulkan-drivers=kosmickrisp -Dgallium-drivers= -Dopengl=false -Dzstd=disabled)
mesa_patches=("$ROOT"/tools/deps/mesa/0*.patch)
signature="$(ref_of mesa) ${MESA_OPTS[*]} macos $MACOSX_DEPLOYMENT_TARGET $(cat "${mesa_patches[@]}" | shasum -a 256 | cut -c1-16)"
if ! done_marker mesa "$signature"; then
  git -C "$WORK/mesa" checkout -q .
  git -C "$WORK/mesa" apply "${mesa_patches[@]}"
  python3 -m venv "$WORK/mesa-venv"
  "$WORK/mesa-venv/bin/pip" install --quiet mako packaging pyyaml
  rm -rf "$WORK/mesa/_build"
  (
    PATH="$WORK/mesa-venv/bin:$(brew --prefix llvm)/bin:$(brew --prefix bison)/bin:$PATH"  # exported above
    # Apple's compiler builds the driver; Homebrew's LLVM only serves its precompiled shaders.
    export CC=/usr/bin/clang CXX=/usr/bin/clang++ OBJC=/usr/bin/clang
    meson setup "$WORK/mesa/_build" "$WORK/mesa" "${MESA_OPTS[@]}"
    meson compile -C "$WORK/mesa/_build"
    meson install -C "$WORK/mesa/_build"
  )
  mark mesa "$signature"
fi
cmake_dep sdl3 -DSDL_TESTS=OFF -DSDL_EXAMPLES=OFF

if ! done_marker nanobench "$(ref_of nanobench)"; then
  install -d "$PREFIX/include"
  install -m 644 "$WORK/nanobench/src/include/nanobench.h" "$PREFIX/include/nanobench.h"
  mark nanobench "$(ref_of nanobench)"
fi

# With its FreeType loader, as on Linux: without it, the interface refuses CFF2 and variable fonts (Japanese).
if ! done_marker imgui "$(ref_of imgui) freetype"; then
  rm -rf "$PREFIX/share/imgui"
  mkdir -p "$PREFIX/share/imgui/misc/freetype"
  cp "$WORK/imgui/"*.h "$WORK/imgui/"*.cpp "$PREFIX/share/imgui/"
  cp "$WORK/imgui/misc/freetype/"imgui_freetype.* "$PREFIX/share/imgui/misc/freetype/"
  mark imgui "$(ref_of imgui) freetype"
fi

# FFmpeg as shared LGPL; VideoToolbox for hardware decoding and the export, Vulkan for libplacebo, SVT-AV1 for the
# AV1 export, which no Mac encodes in hardware. Without autodetection, as on Linux: it linked what the runner
# image has installed (libX11, libxcb, libcurl), and dylibbundler put it in the app.
FFMPEG_OPTS=(--prefix="$PREFIX" --enable-shared --disable-static
  --disable-programs --disable-doc --disable-debug --disable-autodetect --disable-bzlib --enable-zlib
  --enable-videotoolbox --enable-vulkan --enable-libdav1d --enable-libsvtav1
  --extra-cflags="-I$PREFIX/include -mmacosx-version-min=$MACOSX_DEPLOYMENT_TARGET"
  --extra-ldflags="-L$PREFIX/lib -mmacosx-version-min=$MACOSX_DEPLOYMENT_TARGET"
  --install-name-dir="$PREFIX/lib")
signature="$(ref_of ffmpeg) ${FFMPEG_OPTS[*]}"
if ! done_marker ffmpeg "$signature"; then
  (cd "$WORK/ffmpeg" && ./configure "${FFMPEG_OPTS[@]}" && make -j "$JOBS" && make install)
  mark ffmpeg "$signature"
fi

PLACEBO_OPTS=(--prefix="$PREFIX" --libdir=lib
  --buildtype=release -Dvulkan=enabled -Dshaderc=enabled -Dglslang=disabled -Dlcms=enabled
  -Dopengl=disabled -Dd3d11=disabled -Dlibdovi=disabled -Dunwind=disabled -Dxxhash=disabled
  -Ddemos=false -Dtests=false
  -Dvulkan-registry="$PREFIX/share/vulkan/registry/vk.xml")
# The Vulkan registry comes from vulkan-headers, the linked libvulkan from vulkan-loader: another version of
# either rebuilds libplacebo (a copy linked to Homebrew's no longer loads). The presentation patch, the same
# as on Linux and in the vcpkg port: the player reads its types (pl_vulkan_present, placebo_feedback.h); its
# sum enters the signature.
placebo_patch="$ROOT/ports/libplacebo/0001-kirari-present-timing.patch"
signature="$(ref_of libplacebo) ${PLACEBO_OPTS[*]} vulkan-headers $(ref_of vulkan-headers) vulkan-loader $(ref_of vulkan-loader) $(shasum -a 256 "$placebo_patch" | cut -c1-16)"
if ! done_marker libplacebo "$signature"; then
  git -C "$WORK/libplacebo" submodule update --init --depth 1 -q
  # Applied once: already there (an interrupted build), nothing to redo.
  if ! git -C "$WORK/libplacebo" apply --reverse --check "$placebo_patch" 2>/dev/null; then
    git -C "$WORK/libplacebo" apply "$placebo_patch"
  fi
  rm -rf "$WORK/libplacebo/_build"
  meson setup "$WORK/libplacebo/_build" "$WORK/libplacebo" "${PLACEBO_OPTS[@]}"
  meson compile -C "$WORK/libplacebo/_build"
  meson install -C "$WORK/libplacebo/_build"
  mark libplacebo "$signature"
fi

# Line breaking according to Unicode (UAX #14), which libass takes from libunibreak.
if ! done_marker libunibreak "$(ref_of libunibreak)"; then
  (cd "$WORK/libunibreak" && ./autogen.sh && ./configure --prefix="$PREFIX" --disable-static \
    && make -j "$JOBS" && make install)
  mark libunibreak "$(ref_of libunibreak)"
fi

# Upstream libass, plus multithreaded rendering (ports/libass/multithreaded-rendering.patch, as on Linux and
# in vcpkg), applied once on the clone. Assembler, libunibreak and threads required: without them, configure
# goes ahead with a mere warning.
LIBASS_PATCH="$ROOT/ports/libass/multithreaded-rendering.patch"
signature="$(ref_of libass) $(shasum -a 256 "$LIBASS_PATCH" | cut -c1-16) asm libunibreak threads $(ref_of libunibreak)"
if ! done_marker libass "$signature"; then
  git -C "$WORK/libass" apply --reverse --check "$LIBASS_PATCH" 2>/dev/null \
    || git -C "$WORK/libass" apply "$LIBASS_PATCH"
  (cd "$WORK/libass" && ./autogen.sh && ./configure --prefix="$PREFIX" --disable-static \
    --enable-asm --enable-libunibreak --enable-threads && make -j "$JOBS" && make install)
  mark libass "$signature"
fi

# The licence texts of what the package ships or links statically, in share/licenses/<name>: package-macos.sh copies
# them into the app. The sources are all there, cached prefix or not. The Homebrew libraries carry their own.
LICENCES=(
  "ffmpeg LICENSE.md COPYING.LGPLv2.1"
  "libplacebo LICENSE"
  "libass COPYING"
  "libunibreak LICENCE"
  "sdl3 LICENSE.txt"
  "spdlog LICENSE"
  "tomlplusplus LICENSE"
  "imgui LICENSE.txt"
  "vulkan-loader LICENSE.txt"
  "mesa docs/license.rst licenses/MIT"
)
rm -rf "$PREFIX/share/licenses"
for entry in "${LICENCES[@]}"; do
  read -r name files <<<"$entry"
  mkdir -p "$PREFIX/share/licenses/$name"
  for file in $files; do cp "$WORK/$name/$file" "$PREFIX/share/licenses/$name/"; done
done

echo "Dependencies ready in $PREFIX"
