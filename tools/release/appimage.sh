#!/usr/bin/env bash
# AppImage du lecteur Linux : un seul fichier à rendre exécutable et à lancer, sans installation.
#
#   tools/release/appimage.sh <kirari-linux-x64.tar.gz> [fichier-de-sortie]
#
# Prend l'archive de package-linux.sh (le lecteur, le backend Vulkan, leurs bibliothèques) et en fait
# kirari-linux-x86_64.AppImage. Les moteurs (TensorRT) se téléchargent comme avant dans
# le dossier de données de l'utilisateur ; aucun fichier de NVIDIA n'est dedans. Une nouvelle version se
# signale (notification) et se télécharge depuis la page des releases, comme pour les autres paquets. La
# fiche « Ouvrir avec » pointe sur le fichier .AppImage (variable APPIMAGE, posée par le lanceur). appimagetool est téléchargé à la version et
# à l'empreinte épinglées dans versions.env.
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
[ -x "$STAGE/kirari" ] || { echo "$ARCHIVE : pas de kirari exécutable à la racine" >&2; exit 1; }
python3 "$HERE/check-production-package.py" --stage "$STAGE" linux
cp -a "$STAGE"/. "$APPDIR/usr/lib/kirari/"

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
GenericName=Lecteur vidéo
Comment=Anime agrandi et interpolé en temps réel
Icon=kirari
Exec=kirari %f
Terminal=false
Categories=AudioVideo;Video;Player;
MimeType=video/mp4;video/x-matroska;video/webm;video/x-msvideo;video/quicktime;video/mpeg;video/x-flv;video/ogg;
DESK
cp "$HERE/linux/kirari.png" "$APPDIR/kirari.png"

TOOL="$WORK/appimagetool"
curl -fsSL --proto =https --retry 5 --retry-delay 5 -o "$TOOL" \
  "https://github.com/AppImage/appimagetool/releases/download/$TOOL_VERSION/appimagetool-x86_64.AppImage"
# Une étiquette de release se modifie : l'outil n'est lancé que s'il a l'empreinte épinglée (A28-16).
echo "$TOOL_SHA256  $TOOL" | sha256sum -c --quiet - || { echo "appimagetool : SHA-256 inattendu" >&2; exit 1; }
chmod +x "$TOOL"
# Le runtime aussi est épinglé : sans --runtime-file, appimagetool le télécharge lui-même, sans le vérifier (B51-13).
RUNTIME="$WORK/runtime-x86_64"
curl -fsSL --proto =https --retry 5 --retry-delay 5 -o "$RUNTIME" "$APPIMAGE_RUNTIME_URL"
echo "$APPIMAGE_RUNTIME_SHA256  $RUNTIME" | sha256sum -c --quiet - || { echo "runtime AppImage : SHA-256 inattendu" >&2; exit 1; }
# Sans FUSE (poste de CI) : l'outil s'extrait lui-même avant de s'exécuter.
ARCH=x86_64 "$TOOL" --appimage-extract-and-run --no-appstream --runtime-file "$RUNTIME" "$APPDIR" "$OUT"
chmod +x "$OUT"
echo "$OUT"
