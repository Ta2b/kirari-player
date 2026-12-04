#!/usr/bin/env bash
# Vérifie les fichiers d'une release du lecteur avant de la publier (job « publier » de release.yml) :
#   - les archives de Linux et de Windows sont là (celle de macOS, hors cible, est facultative : B51-11) ;
#   - chacune a l'inventaire de production (check-production-package.py) : le lecteur, ses modèles, le backend
#     Vulkan et le module CUDA natif (ADR 0018 §2 : livré dans l'archive, plus de paquet ni d'index de moteur).
#
#   tools/release/check-release.sh <étiquette> <dossier des fichiers téléchargés>
set -euo pipefail

[ $# -eq 2 ] || { sed -n '2,7p' "$0"; exit 2; }
tag=$1 dir=$2
root="$(cd "$(dirname "$0")/../.." && pwd)"
fail=0
error() { echo "::error::$*" >&2; fail=1; }

for f in kirari-linux-x64.tar.gz kirari-windows-x64.zip; do
  [ -s "$dir/$f" ] || error "$tag : $f absent de la release"
done
[ -s "$dir/kirari-macos-arm64.zip" ] || echo "::warning::$tag : pas d'archive macOS (hors cible) : publiée sans elle"
[ "$fail" -eq 0 ] || exit 1
python3 "$root/tools/release/check-production-package.py" --archive "$dir/kirari-linux-x64.tar.gz" linux
python3 "$root/tools/release/check-production-package.py" --archive "$dir/kirari-windows-x64.zip" windows
echo "$tag : release complète"
