#!/usr/bin/env bash
# The update public key has three copies (B51-17): CMakeLists.txt (the one compiled into the player),
# verify-download.sh (a script users copy, which must stay self-contained) and docs/verifying-releases.md.
# They say the same thing, or CI fails; the backup key too, between CMakeLists.txt and verify-download.sh.
set -euo pipefail
cd "$(dirname "$0")/../.."
cmake="$(sed -n 's/^set(KIRARI_UPDATE_PUBKEY "\([0-9a-f]*\)".*/\1/p' src/app/CMakeLists.txt)"
[[ "$cmake" =~ ^[0-9a-f]{64}$ ]] || { echo "public key unreadable in src/app/CMakeLists.txt" >&2; exit 1; }
verify="$(sed -n 's/^pub=\${KIRARI_UPDATE_PUBKEY:-\([0-9a-f]*\)}.*/\1/p' tools/release/verify-download.sh)"
[ "$verify" = "$cmake" ] || { echo "verify-download.sh: key \"$verify\" instead of the player's ($cmake)" >&2; exit 1; }
backup_cmake="$(sed -n 's/^set(KIRARI_UPDATE_PUBKEY_BACKUP "\([0-9a-f]*\)".*/\1/p' src/app/CMakeLists.txt)"
backup_verify="$(sed -n 's/^backup=\${KIRARI_UPDATE_PUBKEY_BACKUP:-\([0-9a-f]*\)}.*/\1/p' tools/release/verify-download.sh)"
[ "$backup_verify" = "$backup_cmake" ] \
  || { echo "verify-download.sh: backup key \"$backup_verify\" instead of the player's ($backup_cmake)" >&2; exit 1; }
grep -q "$cmake" docs/verifying-releases.md || { echo "docs/verifying-releases.md does not quote the player's key ($cmake)" >&2; exit 1; }
echo "update public key: three copies agree"
