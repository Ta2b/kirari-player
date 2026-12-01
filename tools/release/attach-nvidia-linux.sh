#!/usr/bin/env bash
# Joint le paquet TensorRT construit sur un poste NVIDIA à la release d'une étiquette, AVANT de pousser
# l'étiquette. release-linux.yml télécharge ensuite engines-nvidia.lock de la release et en fusionne
# les moteurs (et leurs fichiers NVIDIA, [[vendor_file]]) dans l'engines.lock qu'il joint (package-linux.sh,
# KIRARI_ENGINES_LOCK) ; l'archive du moteur reste celle du poste, son SHA-256 est déjà dans l'index.
#
#   1. sur le poste, à l'étiquette visée (le SHA-256 de l'archive en dépend : pas de commit entre-temps) :
#        KIRARI_WITH_CUDA=ON KIRARI_TENSORRT_ROOT=<racine TensorRT> KIRARI_PACKAGE_NVIDIA=1 \
#        KIRARI_DEPS_PREFIX=<prefixe> KIRARI_RELEASE_REPO=<dépôt des releases> KIRARI_RELEASE_TAG=v0.3.0 \
#        tools/release/package-linux.sh <dossier>
#   2. tools/release/attach-nvidia-linux.sh <dossier> v0.3.0              # contrôle seulement
#      tools/release/attach-nvidia-linux.sh <dossier> v0.3.0 --publish    # crée la release si besoin et joint
#   3. git tag v0.3.0 && git push origin v0.3.0                            # la CI fait le reste
#
# KIRARI_RELEASE_REPO : le dépôt des releases (défaut : la variable KIRARI_RELEASE_REPO du dépôt, sinon le dépôt
# courant), le même qu'à l'étape 1 : les liens de l'index le nomment.
set -euo pipefail

dir="${1:?dossier de sortie de package-linux.sh}"
tag="${2:?étiquette (v0.3.0)}"
publish=""
[ "${3:-}" = "--publish" ] && publish=1

archive="$dir/kirari-engine-tensorrt-linux-x64.tar.gz"
lock="$dir/engines.lock"
[ -f "$archive" ] || { echo "$archive absent : le paquet TensorRT n'a pas été construit (KIRARI_PACKAGE_NVIDIA=1)" >&2; exit 1; }
[ -f "$lock" ] || { echo "$lock absent" >&2; exit 1; }

repo="${KIRARI_RELEASE_REPO:-$(gh variable get KIRARI_RELEASE_REPO 2>/dev/null || gh repo view --json nameWithOwner -q .nameWithOwner)}"
here="$(dirname "$0")"
python3 "$here/check-vendor.py" --release-lock "$repo" "$lock"

# Rien de NVIDIA dans l'archive ; le verrou livré doit porter le constructeur exact.
"$(dirname "$0")/check-engine-archive.sh" "$archive" "$lock"

sha="$(sha256sum "$archive" | cut -d' ' -f1)"
size="$(stat -c %s "$archive")"
url="https://github.com/$repo/releases/download/$tag/kirari-engine-tensorrt-linux-x64.tar.gz"
# L'index doit nommer cette archive, à cette étiquette et dans ce dépôt, avec ce hachage et cette taille.
for want in "url = \"$url\"" "sha256 = \"$sha\"" "size = $size"; do
  grep -qxF "$want" "$lock" || { echo "$lock ne contient pas : $want (étiquette ou dépôt différents de ceux de la construction ?)" >&2; exit 1; }
done
vendor="$(grep -c '^\[\[vendor_file\]\]' "$lock" || true)"
[ "$vendor" -ge 1 ] || { echo "$lock n'a aucun [[vendor_file]] : sans eux le moteur s'installerait sans les bibliothèques de NVIDIA" >&2; exit 1; }

# engines-nvidia.lock : les moteurs et fichiers de NVIDIA seulement (TensorRT, et RTX HDR s'il est là).
out="$dir/engines-nvidia.lock"
awk '
  BEGIN { print "version = 1" }
  function flush() { if (block != "" && id == "tensorrt") printf "\n%s", block; block = ""; id = "" }
  /^\[\[(engine|vendor_file)\]\]$/ { flush(); block = $0 "\n"; inside = 1; next }
  /^\[/ { flush(); inside = 0; next }
  inside && /^id = / { id = $3; gsub(/"/, "", id) }
  inside && NF { block = block $0 "\n" }
  END { flush() }' "$lock" > "$out"
python3 "$here/check-vendor.py" --release-lock "$repo" "$out"
echo "archive      : $archive ($size octets, sha256 $sha)"
echo "index NVIDIA : $out ($(grep -c '^\[\[engine\]\]' "$out") moteur(s), $(grep -c '^\[\[vendor_file\]\]' "$out") fichier(s) NVIDIA)"
echo "release      : $repo $tag"

if [ -z "$publish" ]; then
  echo "Contrôle seulement. Pour joindre : relancer avec --publish, puis pousser l'étiquette $tag."
  exit 0
fi
gh release view "$tag" -R "$repo" >/dev/null 2>&1 || gh release create "$tag" -R "$repo" --prerelease --latest=false --title "$tag" --notes "$tag"
# Les moteurs d'un autre système déjà joints à cette release (TensorRT Windows) restent dans l'index : le lecteur
# relit engines-nvidia.lock de sa release au lancement (src/app/play/engines/engine_online.h).
previous="$(mktemp)"
if gh release download "$tag" -R "$repo" -p engines-nvidia.lock -O "$previous" --clobber 2>/dev/null; then
  awk '
    function flush() { if (block != "" && platform != "linux") printf "\n%s", block; block = ""; platform = "" }
    /^\[\[(engine|vendor_file)\]\]$/ { flush(); block = $0 "\n"; inside = 1; next }
    /^\[/ { flush(); inside = 0; next }
    inside && /^platform = / { platform = $3; gsub(/"/, "", platform) }
    inside && NF { block = block $0 "\n" }
    END { flush() }' "$previous" >> "$out"
fi
rm -f "$previous"
python3 "$here/check-vendor.py" --release-lock "$repo" "$out"
# Les releases fixes trt-<empreinte> sont immuables : leur SHA-256 est déjà dans l'index signé de releases du lecteur.
# Une archive refaite (une construction n'est pas reproductible à l'octet) ne la remplace jamais (B51-02).
clobber=(--clobber)
case "$tag" in
  trt-*)
    if gh release view "$tag" -R "$repo" --json assets -q '.assets[].name' 2>/dev/null | grep -qx 'engines-nvidia.lock'; then
      echo "$repo $tag a déjà son paquet TensorRT : une release trt-* ne se réécrit pas (un autre appel l'a joint entre-temps ?)" >&2
      exit 1
    fi
    clobber=() ;;
esac
if [ ${#clobber[@]} -eq 0 ]; then
  # trt-* : l'archive d'abord, le lock en dernier. Le lock (absent, vérifié plus haut) est ce qui dit « publié » :
  # un envoi interrompu laisse une archive orpheline, que la reprise remplace, jamais un lock sans archive (C51-11).
  gh release upload "$tag" -R "$repo" --clobber "$archive"
  gh release upload "$tag" -R "$repo" "$out"
else
  gh release upload "$tag" -R "$repo" "${clobber[@]}" "$archive" "$out"
fi
case "$tag" in
  trt-*) echo "Joint à $repo $tag : release fixe, lue par Release Linux pour toutes les étiquettes (pas d'étiquette à pousser)." ;;
  *)     echo "Joint à $repo $tag. Pousser maintenant l'étiquette (ou relancer Release si elle existe : le lecteur ne croit engines-nvidia.lock que signé) : git tag $tag && git push origin $tag" ;;
esac
