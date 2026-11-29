#!/usr/bin/env bash
# Vérifie les fichiers d'une release du lecteur avant de la publier (job « publier » de release.yml) :
#   - les archives de Linux et de Windows sont là (celle de macOS, hors cible, est facultative : B51-11) ;
#   - pour une release finale, l'engines.lock de Linux et celui du zip Windows nomment chacun un moteur tensorrt de
#     leur plateforme (décision de Tatoub : chaque release a un paquet TensorRT Windows et Linux, A28-01) ;
#   - chaque lien de ces index vise le dépôt des releases ou les archives de NVIDIA (A28-05) ;
#   - chaque moteur TensorRT d'une release finale a ses [[vendor_file]] (sans eux, il s'installerait sans les
#     bibliothèques de NVIDIA) et son archive existe vraiment, avec la taille et le SHA-256 que l'index annonce : un
#     paquet trt-* réécrit après coup n'est plus signé « latest » sans qu'on le voie (B51-02, B51-16).
#     KIRARI_CHECK_ARCHIVES=0 saute le téléchargement des archives (essais hors ligne).
#
#   KIRARI_RELEASE_REPO=… tools/release/check-release.sh <étiquette> <dossier des fichiers téléchargés>
set -euo pipefail

[ $# -eq 2 ] || { sed -n '2,13p' "$0"; exit 2; }
tag=$1 dir=$2
root="$(cd "$(dirname "$0")/../.." && pwd)"
repo="${KIRARI_RELEASE_REPO:-$(sed -n 's/^KIRARI_RELEASE_REPO=//p' "$root/tools/release/versions.env")}"
final=true
[[ "$tag" == *-* ]] && final=false
fail=0
error() { echo "::error::$*" >&2; fail=1; }

for f in kirari-linux-x64.tar.gz kirari-windows-x64.zip engines.lock; do
  [ -s "$dir/$f" ] || error "$tag : $f absent de la release"
done
[ -s "$dir/kirari-macos-arm64.zip" ] || echo "::warning::$tag : pas d'archive macOS (hors cible) : publiée sans elle"
[ "$fail" -eq 0 ] || exit 1
python3 "$root/tools/release/check-production-package.py" --archive "$dir/kirari-linux-x64.tar.gz" linux
python3 "$root/tools/release/check-production-package.py" --archive "$dir/kirari-windows-x64.zip" windows

# L'engines.lock de Linux est lu dans l'archive vérifiée, comme celui de Windows ci-dessous : le fichier joint à
# part à la release n'est lié à aucune construction, et c'est lui qui nomme le module que l'index signé fera
# installer (C51-01). Il ne sert plus : il est remplacé par celui de l'archive, et une différence est une erreur.
python3 -I - "$dir/kirari-linux-x64.tar.gz" "$dir/engines.lock" <<'PY' || fail=1
import sys, tarfile
with tarfile.open(sys.argv[1], "r:gz") as t:
    members = [m for m in t.getmembers() if m.isfile() and m.name.split("/")[-1] == "engines.lock"]
    if not members:
        sys.exit("::error::kirari-linux-x64.tar.gz sans engines.lock")
    inside = t.extractfile(members[0]).read()
try:
    joint = open(sys.argv[2], "rb").read()
except FileNotFoundError:
    joint = None
open(sys.argv[2], "wb").write(inside)
if joint is not None and joint != inside:
    sys.exit("::error::l'engines.lock joint à la release n'est pas celui de kirari-linux-x64.tar.gz : fichier remplacé ou resté d'une autre construction")
PY
[ "$fail" -eq 0 ] || exit 1

# L'engines.lock livré dans le zip Windows (kirari/engines.lock ; séparateur / ou \ selon Compress-Archive).
python3 -I - "$dir/kirari-windows-x64.zip" "$dir/engines-windows.lock" <<'PY'
import sys, zipfile
with zipfile.ZipFile(sys.argv[1]) as z:
    names = [n for n in z.namelist() if n.replace("\\", "/").endswith("engines.lock")]
    if not names:
        sys.exit("kirari-windows-x64.zip sans engines.lock")
    open(sys.argv[2], "wb").write(z.read(names[0]))
PY

has_tensorrt() {  # index plateforme
  awk -v want="$2" '
    /^\[\[/ { e = ($0 == "[[engine]]"); t = 0; p = 0 }
    e && $0 == "id = \"tensorrt\"" { t = 1 }
    e && $0 == "platform = \"" want "\"" { p = 1 }
    t && p { found = 1 }
    END { exit !found }' "$1"
}
# Les archives des moteurs TensorRT d'un index : adresse, taille et SHA-256 relus sur le serveur.
check_archives() {  # index plateforme
  [ "${KIRARI_CHECK_ARCHIVES:-1}" = 0 ] && return 0
  local line url sha size tmp tempdir
  while IFS='|' read -r url sha size; do
    tempdir="$(mktemp -d)"
    tmp="$tempdir/kirari-engine-tensorrt-$2-x64.tar.gz"
    if ! curl -fsSL --proto =https --retry 5 --retry-delay 5 -o "$tmp" "$url"; then
      error "$2 : archive introuvable : $url"
    elif [ "$(wc -c < "$tmp" | tr -d ' ')" != "$size" ] || [ "$(sha256sum "$tmp" | cut -d' ' -f1)" != "$sha" ]; then
      error "$2 : $url n'a pas la taille ou le SHA-256 de l'index (paquet réécrit après coup ?)"
    elif ! "$root/tools/release/check-engine-archive.sh" "$tmp" "$1"; then
      error "$2 : archive du moteur ou verrou NVIDIA refusé ($url)"
    else
      echo "$2 : archive vérifiée ($url)"
    fi
    rm -f "$tmp"; rmdir "$tempdir"
  done < <(awk -v want="$2" '
    function flush() { if (inside && id == "tensorrt" && platform == want) print url "|" sha "|" size; id = platform = url = sha = size = "" }
    /^\[\[/ { flush(); inside = ($0 == "[[engine]]"); next }
    /^\[/ { flush(); inside = 0; next }
    inside && /^id = / { id = $3; gsub(/"/, "", id) }
    inside && /^platform = / { platform = $3; gsub(/"/, "", platform) }
    inside && /^url = / { url = $3; gsub(/"/, "", url) }
    inside && /^sha256 = / { sha = $3; gsub(/"/, "", sha) }
    inside && /^size = / { size = $3 }
    END { flush() }' "$1")
}
for pair in "engines.lock:linux" "engines-windows.lock:windows"; do
  lock="$dir/${pair%%:*}" platform="${pair#*:}"
  tr -d '\r' < "$lock" > "$lock.lf"
  if ! python3 "$root/tools/release/check-vendor.py" --release-lock "$repo" "$lock.lf"; then
    error "$platform : index de release refusé"
    continue  # aucune URL d'un index refusé n'est téléchargée
  fi
  if has_tensorrt "$lock.lf" "$platform"; then
    echo "$platform : paquet TensorRT présent"
    # Des fichiers de NVIDIA à tirer pour cette plateforme (B51-16).
    if ! awk -v want="$platform" '/^\[\[/ { v = ($0 == "[[vendor_file]]"); p = 0 } v && $0 == "platform = \"" want "\"" { found = 1 } END { exit !found }' "$lock.lf"; then
      if [ "$final" = true ]; then error "$platform : aucun [[vendor_file]] : le moteur s'installerait sans les bibliothèques de NVIDIA"
      else echo "::warning::$platform : aucun [[vendor_file]]"; fi
    fi
    check_archives "$lock.lf" "$platform"
  elif [ "$final" = true ]; then
    error "$platform : aucun paquet TensorRT dans l'index d'une release finale"
  else
    echo "::warning::$platform : préversion sans paquet TensorRT"
  fi
done
[ "$fail" -eq 0 ] || exit 1
echo "$tag : release complète"
