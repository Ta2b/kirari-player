#!/usr/bin/env bash
# The update public key has three copies (B51-17): CMakeLists.txt (the one compiled into the player),
# verify-download.sh (a script users copy, which must stay self-contained) and docs/verifying-releases.md.
# They say the same thing, or CI fails.
set -euo pipefail
cd "$(dirname "$0")/../.."
cmake="$(sed -n 's/^set(KIRARI_UPDATE_PUBKEY "\([0-9a-f]*\)".*/\1/p' src/app/CMakeLists.txt)"
[[ "$cmake" =~ ^[0-9a-f]{64}$ ]] || { echo "clé publique illisible dans src/app/CMakeLists.txt" >&2; exit 1; }
verify="$(sed -n 's/^pub=\${KIRARI_UPDATE_PUBKEY:-\([0-9a-f]*\)}.*/\1/p' tools/release/verify-download.sh)"
[ "$verify" = "$cmake" ] || { echo "verify-download.sh : clé « $verify » au lieu de celle du lecteur ($cmake)" >&2; exit 1; }
grep -q "$cmake" docs/verifying-releases.md || { echo "docs/verifying-releases.md ne cite pas la clé du lecteur ($cmake)" >&2; exit 1; }
echo "clé publique des mises à jour : trois copies d'accord"
