#!/usr/bin/env bash
# Linux package of a version: a single player for all GPUs.
#
#   kirari-linux-x64.tar.gz   the player, the Vulkan backend, the native CUDA module (cudart linked
#                             statically, the driver's libcuda; no NVIDIA file) and their libraries
#   symbols/*.debug           our binaries' line tables, kept apart from the archive like the Windows PDBs
#
#   KIRARI_DEPS_PREFIX=<prefix> [KIRARI_WITH_CUDA=ON] [KIRARI_RELEASE_TAG=v0.2.0] [KIRARI_BUILD_TESTS=OFF] \
#     tools/release/package-linux.sh [output-folder]
#
# KIRARI_WITH_CUDA=ON (releases): the CUDA module is built (toolkit of tools/deps/linux-cuda.sh, CUDACXX) and
# goes into the archive, which check-production-package.py then requires; without it, the package only has
# Vulkan (local trials). KIRARI_BUILD_TESTS=OFF (quick release): the unit tests are not compiled, the package
# is the same. KIRARI_BUILD_ONLY=1: configures and compiles without packaging.
#
# patchelf sets each binary on $ORIGIN: nothing depends on the build prefix.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="$(mkdir -p "${1:-$ROOT/build/package}" && cd "${1:-$ROOT/build/package}" && pwd)"
: "${KIRARI_DEPS_PREFIX:?KIRARI_DEPS_PREFIX: the dependency prefix}"
command -v patchelf >/dev/null || { echo "patchelf missing (apt install patchelf)" >&2; exit 1; }
VERSION="$(sed -n 's/^  VERSION \([0-9.]*\)$/\1/p' "$ROOT/CMakeLists.txt")"
TAG="${KIRARI_RELEASE_TAG:-v$VERSION}"
# Reproducible archives: same files, same bytes (the signed update manifest carries their SHA-256). Date: the
# commit's, or SOURCE_DATE_EPOCH.
COMMIT="$(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo unknown)"
EPOCH="${SOURCE_DATE_EPOCH:-$(git -C "$ROOT" log -1 --format=%ct 2>/dev/null || echo 0)}"
pack() {  # parent-folder entry archive.tar.gz: sorted tar, neutral owner, gzip without name or date
  tar --sort=name --owner=0 --group=0 --numeric-owner --mtime="@$EPOCH" -C "$1" -cf - "$2" | gzip -9n > "$3"
}

# A pre-release tag (v0.11.0-rc.1) gives its suffix to the binary: it states the tag's version.
SUFFIX=""
case "$TAG" in "v$VERSION"-*) SUFFIX="${TAG#"v$VERSION"}" ;; esac
# A shipped build refuses to lose a feature to a missing optional dependency (fontconfig, libva, Wayland,
# ImGui's FreeType), which configuration otherwise only reports.
# -g1: the line tables a stack needs, without a changed instruction; split_symbols takes them out of the package.
cmake --preset linux-release -S "$ROOT" -DKIRARI_REQUIRE_OPTIONAL_DEPS=ON -DCMAKE_CXX_FLAGS=-g1 \
  -DKIRARI_WITH_CUDA="${KIRARI_WITH_CUDA:-OFF}" -DKIRARI_VERSION_SUFFIX="$SUFFIX" \
  ${KIRARI_BUILD_TESTS:+-DKIRARI_BUILD_TESTS="$KIRARI_BUILD_TESTS"}
cmake --build --preset linux-release
[ -z "${KIRARI_BUILD_ONLY:-}" ] || exit 0
BUILD="$ROOT/build/linux-release"

# System libraries, never shipped: glibc, display drivers and servers, Vulkan loader, sound.
system_lib() {
  case "$(basename "$1")" in
    ld-linux*|libc.so*|libm.so*|libdl.so*|libpthread.so*|librt.so*|libresolv.so*|libutil.so*) return 0 ;;
    libvulkan.so*|libGL*|libEGL*|libGLX*|libOpenGL*|libnvidia*|libcuda.so*|libdrm*|libgbm*) return 0 ;;
    libX*|libxcb*|libxkbcommon*|libwayland*|libdecor*|libasound*|libpulse*|libpipewire*) return 0 ;;
    libdbus*|libsystemd*|libudev*|libcap*|libgcrypt*|libgpg-error*|liblzma*|libz.so*|libzstd*) return 0 ;;
    libffi*|libexpat*|libbsd*|libmd.so*) return 0 ;;
    libva.so*|libva-*) return 0 ;;  # VA-API: the system's libva finds its drivers (iHD, radeonsi)
    libOpenCL.so*|libze_loader.so*) return 0 ;;  # OpenCL and Level Zero loaders (Intel drivers)
    # Also loaded by the drivers (Mesa, VA-API): a copy older than the system's comes first and breaks them
    # (missing symbol, unreadable /etc/fonts configuration). The glibc 2.38 the build requires (Ubuntu 24.04)
    # guarantees they are recent enough.
    libstdc++.so*|libgcc_s.so*) return 0 ;;
    libglib-2.0*|libgobject-2.0*|libgio-2.0*|libgmodule-2.0*|libpcre2*) return 0 ;;
    libfontconfig*|libfreetype*|libharfbuzz*|libgraphite2*|libpng16*|libbrotli*|libbz2*) return 0 ;;
  esac
  return 1
}

# What the package asks of the system must have the same name on Debian and Ubuntu, Fedora and Arch.
# libbz2.so.1.0, for example, only exists on Debian and Ubuntu (Fedora only has libbz2.so.1): the shipped
# FFmpeg asked for it and the player did not start on Fedora. A library outside this list makes the package
# refused: ship it (system_lib), or do without. libwayland-client.so.0: read by the compositor's presentation
# feedback (wp_presentation, libkirari_wayland_presentation); same name on Debian, Ubuntu, Fedora and Arch,
# and installed with Mesa and SDL3 under Wayland.
PORTABLE_SONAMES=" ld-linux-x86-64.so.2 libc.so.6 libm.so.6 libdl.so.2 libpthread.so.0 librt.so.1
  libresolv.so.2 libutil.so.1 libgcc_s.so.1 libstdc++.so.6 libX11.so.6 libxcb.so.1 libdrm.so.2
  libvulkan.so.1 libva.so.2 libva-drm.so.2 libva-x11.so.2 libOpenCL.so.1 libze_loader.so.1
  libcuda.so.1 libfontconfig.so.1 libfreetype.so.6 libharfbuzz.so.0 libz.so.1 liblzma.so.5
  libzstd.so.1 libwayland-client.so.0 "
PORTABLE_SONAMES="${PORTABLE_SONAMES//$'\n'/ }"

check_portable() {  # folder of the checked binaries, [other folders shipped alongside…]
  local bad=0 f soname dir
  while read -r f; do
    while read -r soname; do
      for dir in "$@"; do [ -e "$dir/$soname" ] && continue 2; done
      case "$PORTABLE_SONAMES" in *" $soname "*) continue ;; esac
      echo "$f asks the system for $soname, a name that is not the same everywhere: ship it or remove it" >&2
      bad=1
    done < <(readelf -d "$f" | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p')
    # No RUNPATH in the package (see origin).
    if readelf -d "$f" | grep -F '(RUNPATH)' >/dev/null; then
      echo "$f carries a RUNPATH, which LD_LIBRARY_PATH overrides: patchelf --force-rpath" >&2
      bad=1
    fi
  done < <(find "$1" -maxdepth 1 -type f -exec sh -c 'file -b "$1" | grep -q ELF' _ {} \; -print)
  return "$bad"
}

# The sound drivers the shipped SDL opens at run time, by the name of their library: PipeWire first, PulseAudio
# without it. SDL's configuration drops, without an error, the one whose headers are missing (APT_PLAYER).
check_sound() {  # libSDL3.so.0
  local driver
  for driver in libpipewire-0.3.so.0 libpulse.so.0; do
    grep -aqF "$driver" "$1" ||
      { echo "$1: built without $driver: install its headers, then run tools/deps/linux-from-source.sh" >&2; return 1; }
  done
}

# The most recent glibc version the binaries of the given folders need ("2.39"), to state it in README.txt instead
# of a hand-written number: check_portable only looks at library names, not symbol versions.
glibc_needed() {  # folders…
  local top f
  for top in "$@"; do
    while read -r f; do
      objdump -T "$f" 2>/dev/null | grep -o 'GLIBC_[0-9][0-9.]*' | sed 's/GLIBC_//'
    done < <(find "$top" -maxdepth 1 -type f -exec sh -c 'file -b "$1" | grep -q ELF' _ {} \; -print)
  done | sort -Vu | tail -1
}

# The non-system dependencies of each given binary, copied into $1 (without overwriting).
copy_deps() {
  local dest="$1"; shift
  local bin lib
  for bin in "$@"; do
    ldd "$bin" | awk '/=> \// {print $3}' | while read -r lib; do
      system_lib "$lib" && continue
      [ -e "$dest/$(basename "$lib")" ] || cp -L "$lib" "$dest/"
    done
  done
}

# The licence texts the shipped libraries require beside them (LGPL, and the copyright notices of the BSD, ISC,
# zlib and MIT ones), in licenses/: those built in the prefix (linux-from-source.sh installs them, with the
# libraries linked statically), and for each library of lib/ taken from the distribution, its package's
# copyright file. A library without a licence text stops the package.
copy_licences() {  # stage
  local dest="$1/licenses" name lib owner pkg bad=0
  mkdir -p "$dest"
  for name in ffmpeg libplacebo libass libunibreak sdl3 spdlog tomlplusplus imgui; do
    [ -d "$KIRARI_DEPS_PREFIX/share/licenses/$name" ] ||
      { echo "licence of $name missing from $KIRARI_DEPS_PREFIX/share/licenses: run tools/deps/linux-from-source.sh" >&2; bad=1; continue; }
    cp -R "$KIRARI_DEPS_PREFIX/share/licenses/$name" "$dest/$name"
  done
  for lib in "$1"/lib/*; do
    name="$(basename "$lib")"
    [ -e "$KIRARI_DEPS_PREFIX/lib/$name" ] && continue
    owner="$(dpkg -S "*x86_64-linux-gnu/$name" 2>/dev/null | head -1 || true)"
    pkg="${owner%%:*}"
    if [ -z "$pkg" ] || [ ! -f "/usr/share/doc/$pkg/copyright" ]; then
      echo "$name: no licence text found (not in the prefix, no Debian copyright file)" >&2; bad=1; continue
    fi
    cp -L "/usr/share/doc/$pkg/copyright" "$dest/$pkg.copyright"
  done
  return "$bad"
}

# The line tables of our binaries go to $OUT/symbols, one <binary>.debug each with its build-id: the stack a user
# sends ("kirari(+0x1a2b3c)") is read with `addr2line -Cfe kirari.debug 0x1a2b3c`. Before patchelf, which moves
# the sections of a file.
split_symbols() {  # binaries…
  local binary
  rm -rf "$OUT/symbols"
  mkdir -p "$OUT/symbols"
  for binary in "$@"; do
    objcopy --only-keep-debug "$binary" "$OUT/symbols/$(basename "$binary").debug"
    strip --strip-debug "$binary"
  done
}

# --force-rpath everywhere: without it patchelf sets a DT_RUNPATH, which LD_LIBRARY_PATH overrides. The
# package then loaded another program's libass or libplacebo (without our patches) as soon as an environment
# exported one. A DT_RPATH comes before LD_LIBRARY_PATH and also applies to indirect dependencies.
origin() {  # rpath $ORIGIN (and $ORIGIN/$2) on each ELF file of folder $1
  local f
  for f in "$1"/*; do
    file -b "$f" | grep -q ELF || continue
    patchelf --force-rpath --set-rpath "\$ORIGIN${2:+:\$ORIGIN/$2}" "$f"
  done
}

# --- The player. ---
STAGE="$OUT/kirari-linux-x64"
rm -rf "$STAGE"
mkdir -p "$STAGE/lib"
cp "$BUILD/src/app/kirari" "$STAGE/"
cp "$BUILD/src/gpu/vulkan/backend/kirari_backend_vulkan.so" "$STAGE/"
MODULES=("$STAGE/kirari_backend_vulkan.so")
# The native CUDA module, next to the player (main.cpp looks for it there): it only asks the system for
# libcuda.so.1, from the driver.
CUDA_MODULE="$BUILD/src/gpu/nvidia/kirari_backend_cuda.so"
CUDA_CHECK=(--without-cuda)
if [ "${KIRARI_WITH_CUDA:-OFF}" = ON ]; then
  [ -f "$CUDA_MODULE" ] || { echo "CUDA module missing: $CUDA_MODULE" >&2; exit 1; }
  cp "$CUDA_MODULE" "$STAGE/"
  MODULES+=("$STAGE/kirari_backend_cuda.so")
  CUDA_CHECK=()
fi
split_symbols "$STAGE/kirari" "${MODULES[@]}"
copy_deps "$STAGE/lib" "$STAGE/kirari" "${MODULES[@]}"
patchelf --force-rpath --set-rpath '$ORIGIN/lib' "$STAGE/kirari" "${MODULES[@]}"
origin "$STAGE/lib"
check_portable "$STAGE/lib"
check_sound "$STAGE/lib/libSDL3.so.0"
check_portable "$STAGE" "$STAGE/lib"
cp "$ROOT/LICENSE" "$ROOT/THIRD_PARTY_NOTICES.md" "$STAGE/"
copy_licences "$STAGE"
# Which commit this package comes from: the tag alone does not guarantee it.
printf 'version %s\ncommit %s\n' "$TAG" "$COMMIT" > "$STAGE/BUILD_INFO.txt"
# The manifest section that updates this copy: the player replaces it itself (update_install.h). The AppImage,
# built from this folder, is recognized by its launcher instead.
printf 'linux-x64\n' > "$STAGE/kirari-package.txt"
# The README states the glibc the binaries really need (measured) and the tag's status.
GLIBC_NEEDED="$(glibc_needed "$STAGE" "$STAGE/lib")"
[ -n "$GLIBC_NEEDED" ] || { echo "glibc version of the binaries unreadable (objdump -T)" >&2; exit 1; }
PREVIEW=""
[[ "$TAG" == *-* ]] && PREVIEW=" (pre-release)"
sed -e "s/@GLIBC@/$GLIBC_NEEDED/" -e "s/@PREVIEW@/$PREVIEW/" \
  "$ROOT/tools/release/linux/README.txt" > "$STAGE/README.txt"
# The icon, which the player installs under ~/.local/share/icons when it registers.
cp "$ROOT/tools/release/linux/kirari.png" "$STAGE/"
# The HDR LUTs (data/luts), read by the player in luts/ next to it.
cp -R "$ROOT/data/luts" "$STAGE/luts"
# The last-resort Japanese font (fonts/), for a Linux without a CJK font (subtitle_fonts.h).
"$ROOT/tools/release/fetch-fonts.sh" "$STAGE/fonts"
# The SPAN and RIFE models, to play right after extraction (KIRARI_WITHOUT_MODELS=1 to do without).
[ -n "${KIRARI_WITHOUT_MODELS:-}" ] || "$ROOT/tools/release/fetch-models.sh" --production "$STAGE/models"

# Every file of the package, last: an update removes those a newer package no longer lists (update_swap.h).
(cd "$STAGE" && find . \( -type f -o -type l \) ! -name kirari-files.txt | sed 's|^\./||' | LC_ALL=C sort) \
  > "$STAGE/kirari-files.txt"

model_check=()
[ -z "${KIRARI_WITHOUT_MODELS:-}" ] || model_check=(--without-models)
python3 "$ROOT/tools/release/check-production-package.py" --stage "$STAGE" linux "${model_check[@]}" "${CUDA_CHECK[@]}"

pack "$OUT" kirari-linux-x64 "$OUT/kirari-linux-x64.tar.gz"
( cd "$OUT" && sha256sum kirari-*.tar.gz > SHA256SUMS )
echo "player: $OUT/kirari-linux-x64.tar.gz"
echo "to attach to the $TAG release: $OUT/kirari-*.tar.gz and SHA256SUMS"
