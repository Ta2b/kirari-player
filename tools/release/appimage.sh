#!/usr/bin/env bash
# AppImage of the Linux player: a single file to make executable and run, without installation.
#
#   tools/release/appimage.sh <kirari-linux-x64.tar.gz> [output-file]
#
# Takes package-linux.sh's archive (the player, the Vulkan backend, the native CUDA module, their libraries)
# and turns it into kirari-linux-x86_64.AppImage; no NVIDIA file is inside. The player replaces the .AppImage
# file itself with the next version's, signed in the manifest's linux-appimage section (update_install.h). The
# "Open with" entry points to the .AppImage file (APPIMAGE variable, set by the launcher). appimagetool is downloaded at the
# version and hash pinned in versions.env.
set -euo pipefail

ARCHIVE="${1:?archive kirari-linux-x64.tar.gz}"
OUT="${2:-$(dirname "$ARCHIVE")/kirari-linux-x86_64.AppImage}"
HERE="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=versions.env
source "$HERE/versions.env"
TOOL_VERSION="$APPIMAGETOOL_VERSION" TOOL_SHA256="$APPIMAGETOOL_SHA256"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

APPDIR="$WORK/Kirari.AppDir"
mkdir -p "$APPDIR/usr/lib/kirari"
tar -xzf "$ARCHIVE" -C "$WORK"
STAGE="$WORK/kirari-linux-x64"
[ -x "$STAGE/kirari" ] || { echo "$ARCHIVE: no kirari executable at the root" >&2; exit 1; }
python3 "$HERE/check-production-package.py" --stage "$STAGE" linux
cp -a "$STAGE"/. "$APPDIR/usr/lib/kirari/"
# The licences of the runtime at the head of the file, which the archive does not have.
mkdir -p "$APPDIR/usr/lib/kirari/licenses/appimage-runtime"
cp "$HERE/../../third_party/appimage-runtime"/*.txt "$APPDIR/usr/lib/kirari/licenses/appimage-runtime/"
# The archive's list does not name them: the list of this folder, under the same check as the archive.
"$HERE/write-file-list.sh" "$APPDIR/usr/lib/kirari"
python3 "$HERE/check-production-package.py" --stage "$APPDIR/usr/lib/kirari" linux

cat > "$APPDIR/AppRun" <<'RUN'
#!/bin/sh
HERE="$(dirname "$(readlink -f "$0")")"
exec "$HERE/usr/lib/kirari/kirari" "$@"
RUN
chmod +x "$APPDIR/AppRun"

cat > "$APPDIR/kirari.desktop" <<'DESK'
[Desktop Entry]
Type=Application
Name=Kirari Player
GenericName=Video Player
GenericName[fr]=Lecteur vidéo
Comment=Upscaled and interpolated anime in real time
Comment[fr]=Anime agrandi et interpolé en temps réel
Icon=kirari
StartupWMClass=io.github.ta2b.kirari
Exec=kirari %f
Terminal=false
Categories=AudioVideo;Video;Player;
MimeType=video/matroska;video/x-matroska;video/webm;video/mp4;video/x-m4v;video/quicktime;video/x-msvideo;video/vnd.avi;video/mpeg;video/mp2t;video/x-flv;video/x-ms-wmv;video/ogg;video/3gpp;video/x-ogm+ogg;video/x-theora+ogg;video/x-ms-asf;application/vnd.ms-asf;
DESK
cp "$HERE/linux/kirari.png" "$APPDIR/kirari.png"

TOOL="$WORK/appimagetool"
curl -fsSL --proto =https --retry 5 --retry-delay 5 -o "$TOOL" \
  "https://github.com/AppImage/appimagetool/releases/download/$TOOL_VERSION/appimagetool-x86_64.AppImage"
# A release tag can be modified: the tool is only run if it has the pinned hash.
echo "$TOOL_SHA256  $TOOL" | sha256sum -c --quiet - || { echo "appimagetool: unexpected SHA-256" >&2; exit 1; }
chmod +x "$TOOL"
# The runtime is pinned too: without --runtime-file, appimagetool downloads it itself, without checking it.
RUNTIME="$WORK/runtime-x86_64"
curl -fsSL --proto =https --retry 5 --retry-delay 5 -o "$RUNTIME" "$APPIMAGE_RUNTIME_URL"
echo "$APPIMAGE_RUNTIME_SHA256  $RUNTIME" | sha256sum -c --quiet - || { echo "AppImage runtime: unexpected SHA-256" >&2; exit 1; }
# Without FUSE (CI machine): the tool extracts itself before running.
ARCH=x86_64 "$TOOL" --appimage-extract-and-run --no-appstream --runtime-file "$RUNTIME" "$APPDIR" "$OUT"
chmod +x "$OUT"
echo "$OUT"
