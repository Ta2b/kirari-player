#!/usr/bin/env bash
# A final release does not go out without a backup key compiled into the player: without it, the active
# signing key (CI secret, the only online copy) cannot be revoked in players already installed. A pre-release
# (tag with "-") does not need one.
#
#   tools/ci/check-backup-key.sh <tag> [src/app/CMakeLists.txt]
set -euo pipefail

[ $# -ge 1 ] || { sed -n '2,7p' "$0"; exit 2; }
tag=$1
cmake="${2:-$(cd "$(dirname "$0")/../.." && pwd)/src/app/CMakeLists.txt}"
[[ "$tag" == *-* ]] && { echo "$tag : préversion, clé de secours facultative"; exit 0; }
active="$(sed -n 's/^set(KIRARI_UPDATE_PUBKEY "\([0-9a-fA-F]*\)".*/\1/p' "$cmake" | tr 'A-F' 'a-f')"
backup="$(sed -n 's/^set(KIRARI_UPDATE_PUBKEY_BACKUP "\([0-9a-fA-F]*\)".*/\1/p' "$cmake" | tr 'A-F' 'a-f')"
if [[ ! "$backup" =~ ^[0-9a-f]{64}$ ]]; then
  echo "::error::$tag : KIRARI_UPDATE_PUBKEY_BACKUP est vide dans src/app/CMakeLists.txt. Créer la paire de secours hors ligne et compiler sa clé publique avant une release finale (docs/signature-des-releases.md, « Clé de secours »)." >&2
  exit 1
fi
if [ "$backup" = "$active" ]; then
  echo "::error::$tag : la clé de secours est la clé active : elle ne protège de rien." >&2
  exit 1
fi
echo "$tag : clé de secours compilée"
