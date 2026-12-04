#!/usr/bin/env bash
# Paquet Linux d'une version : un seul lecteur pour tous les GPU.
#
#   kirari-linux-x64.tar.gz   le lecteur, le backend Vulkan, le module CUDA natif (ADR 0018 §2 : cudart lié en
#                             statique, libcuda du pilote ; aucun fichier de NVIDIA) et leurs bibliothèques
#
#   KIRARI_DEPS_PREFIX=<prefixe> [KIRARI_WITH_CUDA=ON] [KIRARI_RELEASE_TAG=v0.2.0] [KIRARI_BUILD_TESTS=OFF] \
#     tools/release/package-linux.sh [dossier-de-sortie]
#
# KIRARI_WITH_CUDA=ON (releases) : le module CUDA se construit (kit de tools/deps/linux-cuda.sh, CUDACXX) et entre
# dans l'archive, que check-production-package.py exige alors ; sans lui, le paquet n'a que Vulkan (essais locaux).
# KIRARI_BUILD_TESTS=OFF (Release rapide) : les tests unitaires ne se compilent pas, le paquet est le même.
# KIRARI_BUILD_ONLY=1 : configure et compile sans empaqueter.
#
# patchelf range chaque binaire sur $ORIGIN : rien ne dépend du préfixe de construction.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="$(mkdir -p "${1:-$ROOT/build/package}" && cd "${1:-$ROOT/build/package}" && pwd)"
: "${KIRARI_DEPS_PREFIX:?KIRARI_DEPS_PREFIX : le préfixe des dépendances}"
command -v patchelf >/dev/null || { echo "patchelf manquant (apt install patchelf)" >&2; exit 1; }
VERSION="$(sed -n 's/^  VERSION \([0-9.]*\)$/\1/p' "$ROOT/CMakeLists.txt")"
TAG="${KIRARI_RELEASE_TAG:-v$VERSION}"
# Archives reproductibles : mêmes fichiers, mêmes octets (le manifeste signé des mises à jour porte leur SHA-256).
# Date : celle du commit, ou SOURCE_DATE_EPOCH.
COMMIT="$(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo inconnu)"
EPOCH="${SOURCE_DATE_EPOCH:-$(git -C "$ROOT" log -1 --format=%ct 2>/dev/null || echo 0)}"
pack() {  # dossier-parent entrée archive.tar.gz : tar trié, propriétaire neutre, gzip sans nom ni date
  tar --sort=name --owner=0 --group=0 --numeric-owner --mtime="@$EPOCH" -C "$1" -cf - "$2" | gzip -9n > "$3"
}

# Une étiquette de préversion (v0.11.0-rc.1) donne son suffixe au binaire : il dit la version de l'étiquette (A26-04).
SUFFIX=""
case "$TAG" in "v$VERSION"-*) SUFFIX="${TAG#"v$VERSION"}" ;; esac
cmake --preset linux-release -S "$ROOT" \
  -DKIRARI_WITH_CUDA="${KIRARI_WITH_CUDA:-OFF}" -DKIRARI_VERSION_SUFFIX="$SUFFIX" \
  ${KIRARI_BUILD_TESTS:+-DKIRARI_BUILD_TESTS="$KIRARI_BUILD_TESTS"}
cmake --build --preset linux-release
[ -z "${KIRARI_BUILD_ONLY:-}" ] || exit 0
BUILD="$ROOT/build/linux-release"

# Bibliothèques du système, jamais livrées : glibc, pilotes et serveurs d'affichage, chargeur
# Vulkan, son.
system_lib() {
  case "$(basename "$1")" in
    ld-linux*|libc.so*|libm.so*|libdl.so*|libpthread.so*|librt.so*|libresolv.so*|libutil.so*) return 0 ;;
    libvulkan.so*|libGL*|libEGL*|libGLX*|libOpenGL*|libnvidia*|libcuda.so*|libdrm*|libgbm*) return 0 ;;
    libX*|libxcb*|libxkbcommon*|libwayland*|libdecor*|libasound*|libpulse*|libpipewire*) return 0 ;;
    libdbus*|libsystemd*|libudev*|libcap*|libgcrypt*|libgpg-error*|liblzma*|libz.so*|libzstd*) return 0 ;;
    libffi*|libexpat*|libbsd*|libmd.so*) return 0 ;;
    libva.so*|libva-*) return 0 ;;  # VA-API : la libva du système trouve ses pilotes (iHD, radeonsi)
    libOpenCL.so*|libze_loader.so*) return 0 ;;  # chargeurs OpenCL et Level Zero (pilotes Intel)
    # Chargées aussi par les pilotes (Mesa, VA-API) : une copie plus ancienne que celle du système
    # passe avant elle et les casse (symbole manquant, configuration de /etc/fonts illisible).
    # La glibc 2.38 qu'exige la construction (Ubuntu 24.04) les garantit assez récentes.
    libstdc++.so*|libgcc_s.so*) return 0 ;;
    libglib-2.0*|libgobject-2.0*|libgio-2.0*|libgmodule-2.0*|libpcre2*) return 0 ;;
    libfontconfig*|libfreetype*|libharfbuzz*|libgraphite2*|libpng16*|libbrotli*|libbz2*) return 0 ;;
  esac
  return 1
}

# Ce que le paquet demande au système doit porter le même nom sur Debian et Ubuntu, Fedora et Arch.
# libbz2.so.1.0, par exemple, n'existe que sous Debian et Ubuntu (Fedora n'a que libbz2.so.1) : le
# FFmpeg livré la demandait et le lecteur ne démarrait pas sous Fedora. Une bibliothèque hors de
# cette liste fait refuser le paquet : la livrer (system_lib), ou s'en passer.
# libwayland-client.so.0 : lue par le retour de présentation du compositeur (wp_presentation, libkirari_wayland_presentation) ;
# même nom sur Debian, Ubuntu, Fedora et Arch, et installée avec Mesa et SDL3 sous Wayland.
PORTABLE_SONAMES=" ld-linux-x86-64.so.2 libc.so.6 libm.so.6 libdl.so.2 libpthread.so.0 librt.so.1
  libresolv.so.2 libutil.so.1 libgcc_s.so.1 libstdc++.so.6 libX11.so.6 libxcb.so.1 libdrm.so.2
  libvulkan.so.1 libva.so.2 libva-drm.so.2 libva-x11.so.2 libOpenCL.so.1 libze_loader.so.1
  libcuda.so.1 libfontconfig.so.1 libfreetype.so.6 libharfbuzz.so.0 libz.so.1 liblzma.so.5
  libzstd.so.1 libwayland-client.so.0 "
PORTABLE_SONAMES="${PORTABLE_SONAMES//$'\n'/ }"

check_portable() {  # dossier des binaires vérifiés, [autres dossiers livrés à côté…]
  local bad=0 f soname dir
  while read -r f; do
    while read -r soname; do
      for dir in "$@"; do [ -e "$dir/$soname" ] && continue 2; done
      case "$PORTABLE_SONAMES" in *" $soname "*) continue ;; esac
      echo "$f demande $soname au système, un nom qui n'est pas le même partout : à livrer ou à retirer" >&2
      bad=1
    done < <(readelf -d "$f" | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p')
    # Aucun RUNPATH dans le paquet (voir origin).
    if readelf -d "$f" | grep -F '(RUNPATH)' >/dev/null; then
      echo "$f porte un RUNPATH, que LD_LIBRARY_PATH devance : patchelf --force-rpath" >&2
      bad=1
    fi
  done < <(find "$1" -maxdepth 1 -type f -exec sh -c 'file -b "$1" | grep -q ELF' _ {} \; -print)
  return "$bad"
}

# La plus récente version de la glibc que demandent les binaires des dossiers donnés (« 2.39 »), pour le dire dans
# LISEZMOI.txt au lieu d'un chiffre écrit à la main (C51-14) : check_portable ne regarde que les noms de
# bibliothèques, pas les versions de symboles.
glibc_needed() {  # dossiers…
  local top f
  for top in "$@"; do
    while read -r f; do
      objdump -T "$f" 2>/dev/null | grep -o 'GLIBC_[0-9][0-9.]*' | sed 's/GLIBC_//'
    done < <(find "$top" -maxdepth 1 -type f -exec sh -c 'file -b "$1" | grep -q ELF' _ {} \; -print)
  done | sort -Vu | tail -1
}

# Les dépendances hors système de chaque binaire donné, copiées dans $1 (sans écraser).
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

# --force-rpath partout : sans lui patchelf pose un DT_RUNPATH, que LD_LIBRARY_PATH devance. Le paquet
# chargeait alors le libass ou le libplacebo d'un autre logiciel (sans nos correctifs) dès qu'un environnement
# en exportait un. Un DT_RPATH passe avant LD_LIBRARY_PATH et vaut aussi pour les dépendances indirectes.
origin() {  # rpath $ORIGIN (et $ORIGIN/$2) sur chaque fichier ELF du dossier $1
  local f
  for f in "$1"/*; do
    file -b "$f" | grep -q ELF || continue
    patchelf --force-rpath --set-rpath "\$ORIGIN${2:+:\$ORIGIN/$2}" "$f"
  done
}

# --- Le lecteur. ---
STAGE="$OUT/kirari-linux-x64"
rm -rf "$STAGE"
mkdir -p "$STAGE/lib"
cp "$BUILD/src/app/kirari" "$STAGE/"
cp "$BUILD/src/gpu/vulkan/backend/kirari_backend_vulkan.so" "$STAGE/"
MODULES=("$STAGE/kirari_backend_vulkan.so")
# Le module CUDA natif, à côté du lecteur (main.cpp le cherche là) : il ne demande au système que libcuda.so.1,
# du pilote.
CUDA_MODULE="$BUILD/src/gpu/nvidia/kirari_backend_tensorrt.so"
CUDA_CHECK=(--without-cuda)
if [ "${KIRARI_WITH_CUDA:-OFF}" = ON ]; then
  [ -f "$CUDA_MODULE" ] || { echo "module CUDA absent : $CUDA_MODULE" >&2; exit 1; }
  cp "$CUDA_MODULE" "$STAGE/"
  MODULES+=("$STAGE/kirari_backend_tensorrt.so")
  CUDA_CHECK=()
fi
copy_deps "$STAGE/lib" "$STAGE/kirari" "${MODULES[@]}"
patchelf --force-rpath --set-rpath '$ORIGIN/lib' "$STAGE/kirari" "${MODULES[@]}"
origin "$STAGE/lib"
check_portable "$STAGE/lib"
check_portable "$STAGE" "$STAGE/lib"
cp "$ROOT/LICENSE" "$ROOT/THIRD_PARTY_NOTICES.md" "$STAGE/"
# De quel commit vient ce paquet : l'étiquette seule ne le garantit pas.
printf 'version %s\ncommit %s\n' "$TAG" "$COMMIT" > "$STAGE/BUILD_INFO.txt"
# Le LISEZMOI dit la glibc que les binaires demandent vraiment (mesurée) et l'état de l'étiquette (C51-14).
GLIBC_NEEDED="$(glibc_needed "$STAGE" "$STAGE/lib")"
[ -n "$GLIBC_NEEDED" ] || { echo "version de glibc des binaires illisible (objdump -T)" >&2; exit 1; }
PREVIEW=""
[[ "$TAG" == *-* ]] && PREVIEW=" (préversion)"
sed -e "s/@GLIBC@/$GLIBC_NEEDED/" -e "s/@PREVIEW@/$PREVIEW/" \
  "$ROOT/tools/release/linux/LISEZMOI.txt" > "$STAGE/LISEZMOI.txt"
# L'icône, que le lecteur installe sous ~/.local/share/icons à son inscription (B19-01).
cp "$ROOT/tools/release/linux/kirari.png" "$STAGE/"
# Les LUT d'HDR (data/luts), lues par le lecteur dans luts/ à côté de lui.
cp -R "$ROOT/data/luts" "$STAGE/luts"
# La police japonaise de dernier recours (fonts/), pour un Linux sans police CJK (subtitle_fonts.h).
"$ROOT/tools/release/fetch-fonts.sh" "$STAGE/fonts"
# Les modèles SPAN et RIFE, pour lire dès l'extraction (KIRARI_WITHOUT_MODELS=1 pour s'en passer).
[ -n "${KIRARI_WITHOUT_MODELS:-}" ] || "$ROOT/tools/release/fetch-models.sh" --production "$STAGE/models"

model_check=()
[ -z "${KIRARI_WITHOUT_MODELS:-}" ] || model_check=(--without-models)
python3 "$ROOT/tools/release/check-production-package.py" --stage "$STAGE" linux "${model_check[@]}" "${CUDA_CHECK[@]}"

pack "$OUT" kirari-linux-x64 "$OUT/kirari-linux-x64.tar.gz"
( cd "$OUT" && sha256sum kirari-*.tar.gz > SHA256SUMS )
echo "lecteur : $OUT/kirari-linux-x64.tar.gz"
echo "à joindre à la release $TAG : $OUT/kirari-*.tar.gz et SHA256SUMS"
