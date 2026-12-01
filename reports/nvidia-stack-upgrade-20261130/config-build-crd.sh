#!/usr/bin/env bash
# Prépare un build Release indépendant, jamais de banc ni de téléchargement.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
upgrade="$root/build/chantier-nvidia/upgrade-11.5-20261130"
src="$upgrade/crd-src"
build="$upgrade/crd-build"
cache="$upgrade/build/CMakeCache.txt"
patch_file="$root/reports/rife-d1-crd-fp16-20261129/promotion/rife-d1-crd16-after-route-combined.patch"
mode=${1:---plan}
[[ $# -le 1 && "$mode" =~ ^--(plan|configure|build)$ ]] || { echo 'Usage: bash config-build-crd.sh [--plan|--configure|--build]' >&2; exit 2; }

# Le cache est une preuve, pas un script CMake à réutiliser (chemins internes du témoin).
printf '%s  %s\n' 899d2823c569fbddf23e973a9d5249848033ce970198d2183e34125ce192d72f "$cache" | sha256sum --check --status
printf '%s  %s\n' e5f99f198cd0c06c204de27512b756799f99b8bee93e911b03f13221e1f8fc90 "$patch_file" | sha256sum --check --status
patch --dry-run --silent --reverse --batch --fuzz=0 -p1 -d "$src" -i "$patch_file"
# Même calcul que CMake : tri des fichiers, concaténation des SHA256 hex, SHA256 du résultat.
rife_digest=$(cd "$src/src/gpu/cuda/backend"; LC_ALL=C printf '%s\n' rife_* warp_lib* | LC_ALL=C sort | xargs sha256sum | awk '{printf "%s",$1}' | sha256sum | cut -c1-16)
[[ $rife_digest == d1c25c92430faf67 ]]
cmake_bin=$(sed -n 's/^CMAKE_COMMAND:INTERNAL=//p' "$cache")
[[ -x "$cmake_bin" && ! -L "$build" ]]
args=()
while IFS= read -r line; do
  case "$line" in
    KIRARI_SPAN_DERIVE_OUT:*) args+=("-DKIRARI_SPAN_DERIVE_OUT:PATH=$upgrade/crd-derived") ;;
    *) args+=("-D$line") ;;
  esac
done < <(grep -E '^(KIRARI_[A-Z0-9_]+:(BOOL|PATH|FILEPATH|STRING)|CMAKE_(BUILD_TYPE|CUDA_ARCHITECTURES|CUDA_COMPILER|CXX_COMPILER|C_COMPILER|MAKE_PROGRAM|PREFIX_PATH|[A-Z_]+FLAGS(_RELEASE)?|INSTALL_PREFIX|SKIP_RPATH|SKIP_INSTALL_RPATH):(BOOL|PATH|FILEPATH|STRING|UNINITIALIZED)|([A-Za-z0-9_]+_DIR|PKG_CONFIG_EXECUTABLE):(PATH|FILEPATH))=' "$cache")
configure=("$cmake_bin" -S "$src" -B "$build" -G Ninja "${args[@]}")
compile=("$cmake_bin" --build "$build" --parallel 2 --target kirari kirari_gpu_tests)
printf '%q ' "${configure[@]}"; printf '\n'
printf '%q ' "${compile[@]}"; printf '\n'
if [[ $mode == --plan ]]; then exit 0; fi

# 3,5 Gio doivent rester libres ; réserver 1 Gio pour la compilation et ses temporaires.
# Une configuration ou construction partielle peut donc être refusée avant le lancement.
need=$(( 4608 * 1024 )) # 4,5 Gio dont 3,5 Gio intouchables.
available=$(df -Pk "$upgrade" | awk 'NR==2 {print $4}')
(( available >= need )) || { echo 'Espace insuffisant: 4,5 Gio libres requis avant construction CRD.' >&2; exit 1; }
export PKG_CONFIG_PATH=/home/ta2b/ajp-deps-main/lib/pkgconfig:/home/ta2b/ajp-deps-main/share/pkgconfig
export KIRARI_AB_RIFE_D1_CRD=0
mkdir -p "$upgrade/crd-tmp"
export TMPDIR="$upgrade/crd-tmp" # /tmp est presque plein sur ce poste.
if [[ $mode == --configure ]]; then
  [[ ! -e "$build" ]] || { echo 'Le build CRD existe déjà; ne pas écraser.' >&2; exit 1; }
  "${configure[@]}" 2>&1 | tee "$upgrade/crd-config.log"
  grep -Fq "$rife_digest" "$build/build.ninja"
else
  [[ -f "$build/CMakeCache.txt" ]]
  grep -Fxq "CMAKE_HOME_DIRECTORY:INTERNAL=$src" "$build/CMakeCache.txt"
  grep -Fq "$rife_digest" "$build/build.ninja"
  # Contrôler tous les paramètres KIRARI explicites (à l'exception de la sortie dérivée, privée).
  while IFS= read -r line; do
    [[ $line == KIRARI_SPAN_DERIVE_OUT:* ]] && continue
    grep -Fxq "$line" "$build/CMakeCache.txt" || { echo "Divergence du cache CRD: ${line%%=*}" >&2; exit 1; }
  done < <(grep -E '^KIRARI_[A-Z0-9_]+:(BOOL|PATH|FILEPATH|STRING)=' "$cache")
  "${compile[@]}" 2>&1 | tee "$upgrade/crd-build.log"
fi
available=$(df -Pk "$upgrade" | awk 'NR==2 {print $4}')
(( available >= 3584 * 1024 )) || { echo 'Réserve disque 3,5 Gio non tenue.' >&2; exit 1; }
