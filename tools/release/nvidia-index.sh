#!/usr/bin/env bash
# Écrit l'index des moteurs NVIDIA d'une release (engines-nvidia.lock), que le lecteur relit au lancement
# (src/app/play/engines/engine_online.h) : les blocs [[engine]] et [[vendor_file]] de tensorrt pris dans les index donnés.
# Pour chaque plateforme, le premier index qui en a gagne : passer d'abord l'index du jour, celui des archives ; un
# ancien index joint après coup à la release ne passe plus devant (B51-01, release.yml).
#
# KIRARI_RELEASE_TAG (l'étiquette de la release, « v0.12.0 ») s'écrit dans l'index (tag = "…") avant sa signature : le
# lecteur ne le croit que dans la release qu'il nomme (B51-06).
#
#   [KIRARI_RELEASE_TAG=v0.12.0] tools/release/nvidia-index.sh <sortie> <index>...
set -euo pipefail

[ $# -ge 2 ] || { sed -n '2,9p' "$0"; exit 2; }
out=$1
shift
seen=" "
{
  echo "version = 1"
  [ -z "${KIRARI_RELEASE_TAG:-}" ] || echo "tag = \"$KIRARI_RELEASE_TAG\""
  for lock in "$@"; do
    [ -s "$lock" ] || continue
    blocks="$(tr -d '\r' < "$lock" | awk -v seen="$seen" '
      function flush() {
        if (block != "" && id == "tensorrt" && index(seen, " " platform " ") == 0) { printf "\n%s", block; got[platform] = 1 }
        block = ""; id = ""; platform = ""
      }
      /^\[\[(engine|vendor_file)\]\]$/ { flush(); block = $0 "\n"; inside = 1; next }
      /^\[/ { flush(); inside = 0; next }
      inside && /^id = / { id = $3; gsub(/"/, "", id) }
      inside && /^platform = / { platform = $3; gsub(/"/, "", platform) }
      inside && NF { block = block $0 "\n" }
      END { flush(); for (p in got) printf "\n#plateforme %s\n", p }')"
    for p in $(printf '%s\n' "$blocks" | sed -n 's/^#plateforme //p'); do seen="$seen$p "; done
    printf '%s\n' "$blocks" | grep -v '^#plateforme ' | sed '/./,$!d'
  done
} > "$out"
echo "$out : $(grep -c '^\[\[engine\]\]' "$out" || true) moteur(s) ($seen), $(grep -c '^\[\[vendor_file\]\]' "$out" || true) fichier(s) NVIDIA"
