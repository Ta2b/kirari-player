#!/usr/bin/env bash
# macOS package of the player: Kirari.app (the player, its Vulkan backend, its libraries, KosmicKrisp and the
# models), signed ad hoc, in kirari-macos-arm64-beta.zip and kirari-macos-arm64-beta.dmg (disk image), each with its
# SHA-256 sum.
#
#   KIRARI_DEPS_PREFIX=<prefix> [KIRARI_BUILD_TESTS=OFF] tools/release/package-macos.sh [output-folder]
#
# "beta" is only in the names of the files: the app is Kirari.app. KIRARI_BUILD_TESTS=OFF (quick release): the unit
# tests are not compiled, the package is the same.
# The prefix comes from tools/deps/macos-from-source.sh. dylibbundler (Homebrew) copies each non-system
# library into Contents/Frameworks and rewrites the install paths.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="$(mkdir -p "${1:-$ROOT/build/package}" && cd "${1:-$ROOT/build/package}" && pwd)"
: "${KIRARI_DEPS_PREFIX:?KIRARI_DEPS_PREFIX: the dependency prefix}"
BREW="$(brew --prefix)"
brew install --quiet dylibbundler

# A pre-release tag (KIRARI_RELEASE_TAG=v0.11.0-rc.1) gives its suffix to the binary.
VERSION="$(sed -n 's/^  VERSION \([0-9.]*\)$/\1/p' "$ROOT/CMakeLists.txt")"
SUFFIX=""
case "${KIRARI_RELEASE_TAG:-}" in "v$VERSION"-*) SUFFIX="${KIRARI_RELEASE_TAG#"v$VERSION"}" ;; esac
cmake --preset macos-release -S "$ROOT" -DKIRARI_VERSION_SUFFIX="$SUFFIX" \
  -DKIRARI_REQUIRE_OPTIONAL_DEPS=ON ${KIRARI_BUILD_TESTS:+-DKIRARI_BUILD_TESTS="$KIRARI_BUILD_TESTS"}
cmake --build --preset macos-release
BUILD="$ROOT/build/macos-release"

APP="$OUT/Kirari.app"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/PlugIns" "$APP/Contents/Frameworks" \
  "$APP/Contents/Resources/vulkan/icd.d"
cp "$BUILD/src/app/kirari" "$APP/Contents/MacOS/kirari"
cp "$BUILD/src/gpu/vulkan/backend/kirari_backend_vulkan.so" "$APP/Contents/PlugIns/"
if [ -f "$BUILD/src/gpu/metal/kirari_backend_metal.so" ]; then
  cp "$BUILD/src/gpu/metal/kirari_backend_metal.so" "$APP/Contents/PlugIns/"
fi
if [ -f "$BUILD/src/gpu/metal/kirari_metal.metallib" ]; then
  # Contents/PlugIns may only contain signed Mach-O binaries; resources such as .metallib belong in Resources.
  cp "$BUILD/src/gpu/metal/kirari_metal.metallib" "$APP/Contents/Resources/"
fi
mkdir -p "$APP/Contents/Resources/licenses"
cp "$ROOT/LICENSE" "$ROOT/THIRD_PARTY_NOTICES.md" "$APP/Contents/Resources/licenses/"
cp "$ROOT/third_party/theme-icons/LICENSES.txt" "$APP/Contents/Resources/licenses/theme-icons.txt"
# The HDR LUTs (data/luts), read in luts/ next to SDL_GetBasePath, Contents/Resources here.
cp -R "$ROOT/data/luts" "$APP/Contents/Resources/luts"
# The models, as on Linux and Windows: the player looks for them in models/ next to SDL_GetBasePath,
# Contents/Resources in an .app bundle (unless KIRARI_WITHOUT_MODELS).
if [ -z "${KIRARI_WITHOUT_MODELS:-}" ]; then
  command -v 7z >/dev/null || command -v 7zz >/dev/null || brew install --quiet sevenzip
  # The same weight inventory as the two other platforms.
  "$ROOT/tools/release/fetch-models.sh" --production "$APP/Contents/Resources/models"
fi

# The Vulkan loader and KosmicKrisp, opened at run time: copied by hand from the prefix, at the versions of
# macos-from-source.sh. The loader reads the drivers of Contents/Resources/vulkan/icd.d.
cp -L "$KIRARI_DEPS_PREFIX/lib/libvulkan.1.dylib" "$APP/Contents/Frameworks/"
cp "$KIRARI_DEPS_PREFIX/lib/libvulkan_kosmickrisp.dylib" "$APP/Contents/Frameworks/"
cat > "$APP/Contents/Resources/vulkan/icd.d/kosmickrisp_icd.json" <<'JSON'
{
  "file_format_version": "1.0.1",
  "ICD": {
    "library_path": "../../../Frameworks/libvulkan_kosmickrisp.dylib",
    "library_arch": "64",
    "api_version": "1.4.0"
  }
}
JSON

metal_bundle_args=()
if [ -f "$APP/Contents/PlugIns/kirari_backend_metal.so" ]; then
  metal_bundle_args=(-x "$APP/Contents/PlugIns/kirari_backend_metal.so")
fi
dylibbundler -of -b -cd -d "$APP/Contents/Frameworks" -p @executable_path/../Frameworks/ \
  -s "$KIRARI_DEPS_PREFIX/lib" -s "$BREW/lib" \
  -x "$APP/Contents/MacOS/kirari" -x "$APP/Contents/PlugIns/kirari_backend_vulkan.so" \
  "${metal_bundle_args[@]}" \
  -x "$APP/Contents/Frameworks/libvulkan.1.dylib" -x "$APP/Contents/Frameworks/libvulkan_kosmickrisp.dylib"
# libplacebo names the loader by its full version: dylibbundler copies it a second time under that name. One loader
# in the process, the one the player gives SDL.
for lib in "$APP"/Contents/Frameworks/libvulkan.1.*.dylib; do
  [ -e "$lib" ] || continue
  for bin in "$APP/Contents/MacOS/kirari" "$APP"/Contents/PlugIns/*.so "$APP"/Contents/Frameworks/*.dylib; do
    install_name_tool -change "@executable_path/../Frameworks/$(basename "$lib")" \
      @executable_path/../Frameworks/libvulkan.1.dylib "$bin"
  done
  rm "$lib"
done
# The two copied by hand keep the install path of the prefix, and dylibbundler leaves the search paths of the
# build machine in some libraries: neither exists on a user's Mac.
for name in libvulkan.1.dylib libvulkan_kosmickrisp.dylib; do
  install_name_tool -id "@executable_path/../Frameworks/$name" "$APP/Contents/Frameworks/$name"
done
for bin in "$APP/Contents/MacOS/kirari" "$APP"/Contents/PlugIns/*.so "$APP"/Contents/Frameworks/*.dylib; do
  while IFS= read -r path; do
    case "$path" in @*) ;; *) install_name_tool -delete_rpath "$path" "$bin" ;; esac
  done < <(otool -l "$bin" | awk '/cmd LC_RPATH/ {found = 1} found && $1 == "path" {print $2; found = 0}')
done
# The backend module lives in PlugIns: its dependencies resolve from the executable.
install_name_tool -add_rpath @executable_path/../Frameworks "$APP/Contents/MacOS/kirari" 2>/dev/null || true

# The licence texts of the libraries beside them (LGPL, copyright notices): those of the prefix
# (macos-from-source.sh), then for each library taken from Homebrew the texts at the root of its formula. A library
# without one stops the package.
LICENSES="$APP/Contents/Resources/licenses"
bad=0
for name in ffmpeg libplacebo libass libunibreak sdl3 spdlog tomlplusplus imgui vulkan-loader mesa; do
  cp -R "$KIRARI_DEPS_PREFIX/share/licenses/$name" "$LICENSES/$name" || bad=1
done
for lib in "$APP"/Contents/Frameworks/*.dylib; do
  name="$(basename "$lib")"
  [ ! -e "$KIRARI_DEPS_PREFIX/lib/$name" ] || continue
  found=0
  for source in "$BREW"/opt/*/lib/"$name"; do
    [ -e "$source" ] || continue
    keg="$(cd "$(dirname "$source")/.." && pwd -P)"
    formula="$(basename "$(dirname "$keg")")"
    while IFS= read -r text; do
      mkdir -p "$LICENSES/$formula"
      cp -L "$text" "$LICENSES/$formula/"
      found=1
    done < <(find "$keg" -maxdepth 1 \( -iname 'licen[sc]e*' -o -iname 'copying*' -o -iname 'copyright*' \
      -o -iname 'lgpl*' \) ! -name '*.cfg')
    break
  done
  [ "$found" = 1 ] || { echo "$name: no licence text found (not in the prefix, none in its formula)" >&2; bad=1; }
done
[ "$bad" = 0 ] || exit 1

# The videos Kirari.app opens from the Finder ("Open With", then "Change All" to make it the default player;
# Alternate rank: it takes nobody's place by itself). macOS declares neither .mkv nor .webm: the app imports
# their types. The file arrives through an Apple Event, which SDL3 turns into SDL_EVENT_DROP_FILE.
cat > "$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>Kirari</string>
  <key>CFBundleDisplayName</key><string>Kirari Player</string>
  <key>CFBundleIdentifier</key><string>io.github.ta2b.kirari</string>
  <key>CFBundleExecutable</key><string>kirari</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>${VERSION:-0.2.0}</string>
  <key>CFBundleVersion</key><string>${VERSION:-0.2.0}</string>
  <key>LSMinimumSystemVersion</key><string>26.0</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>CFBundleDocumentTypes</key>
  <array>
    <dict>
      <key>CFBundleTypeName</key><string>Video</string>
      <key>CFBundleTypeRole</key><string>Viewer</string>
      <key>LSHandlerRank</key><string>Alternate</string>
      <key>LSItemContentTypes</key>
      <array><string>public.movie</string><string>org.matroska.mkv</string><string>org.webmproject.webm</string></array>
    </dict>
  </array>
  <key>UTImportedTypeDeclarations</key>
  <array>
    <dict>
      <key>UTTypeIdentifier</key><string>org.matroska.mkv</string>
      <key>UTTypeDescription</key><string>Matroska video</string>
      <key>UTTypeConformsTo</key><array><string>public.movie</string></array>
      <key>UTTypeTagSpecification</key>
      <dict>
        <key>public.filename-extension</key><array><string>mkv</string></array>
        <key>public.mime-type</key><array><string>video/x-matroska</string></array>
      </dict>
    </dict>
    <dict>
      <key>UTTypeIdentifier</key><string>org.webmproject.webm</string>
      <key>UTTypeDescription</key><string>WebM video</string>
      <key>UTTypeConformsTo</key><array><string>public.movie</string></array>
      <key>UTTypeTagSpecification</key>
      <dict>
        <key>public.filename-extension</key><array><string>webm</string></array>
        <key>public.mime-type</key><array><string>video/webm</string></array>
      </dict>
    </dict>
  </array>
</dict>
</plist>
PLIST

# Signing. Without an identity, ad hoc: Gatekeeper refuses the first opening, which System Settings
# > Privacy & Security > Open Anyway then allows. AJP_MACOS_IDENTITY
# ("Developer ID Application: …", keychain already imported): Developer ID signature with the hardened runtime
# and Apple's timestamp. KIRARI_NOTARY_KEY, AJP_NOTARY_KEY_ID and AJP_NOTARY_ISSUER (App Store Connect API
# key, .p8 file): notarisation, then the ticket stapled to the app and to the image.
if [[ -n "${AJP_MACOS_IDENTITY:-}" ]]; then
  codesign --force --deep --options runtime --timestamp --sign "$AJP_MACOS_IDENTITY" "$APP"
  codesign --verify --deep --strict "$APP"
else
  codesign --force --deep --sign - "$APP"
fi
notarize() {
  [[ -n "${AJP_MACOS_IDENTITY:-}" && -n "${KIRARI_NOTARY_KEY:-}" ]] || return 0
  xcrun notarytool submit "$1" --key "$KIRARI_NOTARY_KEY" --key-id "$AJP_NOTARY_KEY_ID" \
    --issuer "$AJP_NOTARY_ISSUER" --wait
}
# The app is notarised through a transit zip, then stapled: the shipped zip carries the ticket.
if [[ -n "${AJP_MACOS_IDENTITY:-}" && -n "${KIRARI_NOTARY_KEY:-}" ]]; then
  (cd "$OUT" && rm -f notarize.zip && ditto -c -k --keepParent Kirari.app notarize.zip)
  notarize "$OUT/notarize.zip"
  rm -f "$OUT/notarize.zip"
  xcrun stapler staple "$APP"
fi
(cd "$OUT" && rm -f kirari-macos-arm64-beta.zip && ditto -c -k --norsrc --noextattr --noqtn --noacl --keepParent Kirari.app \
    kirari-macos-arm64-beta.zip \
  && shasum -a 256 kirari-macos-arm64-beta.zip > kirari-macos-arm64-beta.zip.sha256)
# Disk image: Kirari.app and a shortcut to Applications, to drag (same signature as the zip).
DMG_STAGE="$(mktemp -d)"
cp -R "$APP" "$DMG_STAGE/"
ln -s /Applications "$DMG_STAGE/Applications"
(cd "$OUT" && rm -f kirari-macos-arm64-beta.dmg \
  && hdiutil create -volname "Kirari Player" -srcfolder "$DMG_STAGE" -ov -format UDZO kirari-macos-arm64-beta.dmg)
rm -rf "$DMG_STAGE"
if [[ -n "${AJP_MACOS_IDENTITY:-}" ]]; then
  codesign --force --timestamp --sign "$AJP_MACOS_IDENTITY" "$OUT/kirari-macos-arm64-beta.dmg"
  if [[ -n "${KIRARI_NOTARY_KEY:-}" ]]; then
    notarize "$OUT/kirari-macos-arm64-beta.dmg"
    xcrun stapler staple "$OUT/kirari-macos-arm64-beta.dmg"
  fi
fi
(cd "$OUT" && shasum -a 256 kirari-macos-arm64-beta.dmg > kirari-macos-arm64-beta.dmg.sha256)
echo "Package: $OUT/kirari-macos-arm64-beta.zip and kirari-macos-arm64-beta.dmg"
