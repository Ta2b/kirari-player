#!/usr/bin/env bash
# Lance le paquet Linux tel que l'utilisateur le recevra, extrait dans un dossier propre, avant qu'il soit joint puis
# signé (B51-04) : aucune bibliothèque introuvable (ldd, module CUDA compris, hors libcuda.so.1 du pilote), le lecteur
# répond (--help), il joue un clip en Vulkan logiciel jusqu'à un instantané non vide (CLAUDE.md : xvfb-run kirari
# --software-gpu --snapshot=…), puis le même clip en 64 × 64 avec SPAN Performance du paquet : le module Vulkan se charge,
# le réseau se lit et se construit (environ une minute sur lavapipe), et le journal doit nommer SPAN sur Vulkan.
# L'AppImage, si donnée, passe les mêmes essais par --appimage-extract-and-run, sauf SPAN (même contenu que l'archive).
#
#   tools/release/smoke-linux.sh <kirari-linux-x64.tar.gz> [kirari-linux-x86_64.AppImage] [--inventory-only]
#
# Demande xvfb-run, mesa-vulkan-drivers (lavapipe) et ffmpeg (pour le clip d'essai) ; sans ffmpeg ni xvfb-run, l'instantané
# est sauté avec un avertissement (le reste compte).
set -euo pipefail

[ $# -ge 1 ] || { sed -n '2,13p' "$0"; exit 2; }
archive=$1 appimage=${2:-}
inventory_only=${3:-}
here="$(cd "$(dirname "$0")" && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
# Les moteurs construits et les caches du lecteur restent dans le dossier de l'essai.
export XDG_CACHE_HOME="$work/cache" XDG_DATA_HOME="$work/share"
python3 "$here/check-production-package.py" --archive "$archive" linux
tar -xzf "$archive" -C "$work"
root="$work/kirari-linux-x64"
[ -x "$root/kirari" ] || { echo "::error::$archive : pas de kirari exécutable dans kirari-linux-x64/" >&2; exit 1; }
if [ -n "$appimage" ]; then
  appimage="$(realpath "$appimage")"
  chmod +x "$appimage"
  (cd "$work" && "$appimage" --appimage-extract >/dev/null)
  python3 "$here/check-production-package.py" --stage "$work/squashfs-root/usr/lib/kirari" linux
fi
[ "$inventory_only" != --inventory-only ] || exit 0

# 1. Aucune dépendance introuvable, pour le lecteur et ses deux modules. Le module CUDA lie libcuda.so.1, que le pilote
#    NVIDIA installe et que le runner n'a pas : elle seule est admise absente.
for bin in "$root/kirari" "$root/kirari_backend_vulkan.so" "$root/kirari_backend_cuda.so"; do
  [ -e "$bin" ] || { echo "::error::$(basename "$bin") absent du paquet" >&2; exit 1; }
  if missing="$(ldd "$bin" 2>&1 | grep 'not found' | grep -v '^[[:space:]]*libcuda\.so\.1 ')"; then
    echo "::error::$(basename "$bin") : bibliothèque introuvable depuis le paquet extrait :" >&2
    echo "$missing" >&2
    exit 1
  fi
done
echo "dépendances : toutes trouvées"

# 2. Le lecteur démarre.
"$root/kirari" --help >/dev/null || { echo "::error::kirari --help échoue" >&2; exit 1; }
echo "kirari --help : ok"

# 3. Un clip, joué en Vulkan logiciel jusqu'à un instantané.
snapshot() {  # clip lanceur… : dossier de données propre, instantané à 3 s
  local clip=$1 shot="$work/shot.ppm"
  shift
  rm -rf "$shot" "$work/data"
  xvfb-run -a "$@" --software-gpu --mute --data-dir="$work/data" --snapshot="$shot" --snapshot-at=3 "$clip"
  [ -s "$shot" ] || { echo "::error::instantané absent ou vide" >&2; exit 1; }
}
if command -v ffmpeg >/dev/null && command -v xvfb-run >/dev/null; then
  ffmpeg -loglevel error -f lavfi -i testsrc2=size=640x360:rate=24 -t 6 -c:v libx264 -pix_fmt yuv420p "$work/clip.mkv"
  snapshot "$work/clip.mkv" "$root/kirari" --no-upscale
  echo "lecture et instantané : ok"
  # 4. SPAN Performance sur le moteur Vulkan, sans interpolation (le réseau seul se construit).
  span=2x_AnimeJaNai_HD_V3.1_Performance_SPANF3_b5f48_unshuffle_fp16
  ffmpeg -loglevel error -f lavfi -i testsrc2=size=64x64:rate=24 -t 6 -c:v libx264 -pix_fmt yuv420p "$work/petit.mkv"
  snapshot "$work/petit.mkv" "$root/kirari" --rife=0 --model="$span.onnx"
  if ! grep -q "SPAN ×2 · $span .*· vulkan" "$work/data/kirari.log"; then
    echo "::error::SPAN Performance n'a pas tourné sur le moteur Vulkan (journal du lecteur ci-dessous)" >&2
    tail -n 40 "$work/data/kirari.log" >&2
    exit 1
  fi
  echo "SPAN Performance sur Vulkan : ok"
  if [ -n "$appimage" ]; then
    chmod +x "$appimage"
    snapshot "$work/clip.mkv" "$appimage" --appimage-extract-and-run --no-upscale
    echo "AppImage : ok"
  fi
else
  echo "::warning::ffmpeg ou xvfb-run absent : lecture et instantané sautés"
fi
echo "$archive : paquet lancé avec succès"
