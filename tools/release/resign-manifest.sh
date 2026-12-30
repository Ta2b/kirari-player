#!/usr/bin/env bash
# Re-signs the manifest of a channel ("latest", or test-channel.sh) without whitewashing anything. The folder contains the current manifest
# (manifest.toml and manifest.toml.sig) and the release's downloaded archives. Before signing:
# - each archive the current manifest names is checked against IT (the old manifest's signature included, with
#     the player's active or backup key): an archive replaced since its signature makes the re-signing fail
#     instead of being signed in turn;
#   - an archive the old manifest does not name (macOS, leftover of a trial) does not enter the new one;
#   - its revoked_keys are carried over; sign-manifest.sh refuses one missing from revoked-keys.txt.
#
#   AJP_UPDATE_KEY=/path/key.pem tools/release/resign-manifest.sh VERSION FOLDER BASE-URL [NOTES-URL]
set -euo pipefail

[ $# -ge 3 ] || { sed -n '2,12p' "$0"; exit 2; }
version=$1 dir=$2 base=$3 notes=${4:-}
here="$(cd "$(dirname "$0")" && pwd)"
cmake="$here/../../src/app/CMakeLists.txt"
old="$dir/manifest.old.toml" old_sig="$dir/manifest.old.toml.sig"
mv "$dir/manifest.toml" "$old"
mv "$dir/manifest.toml.sig" "$old_sig"

# The keys the player trusts: the active one, then the backup one if it is compiled in.
if [ -n "${KIRARI_UPDATE_PUBKEYS:-}" ]; then read -r -a keys <<<"$KIRARI_UPDATE_PUBKEYS"
else
  keys=()
  for var in KIRARI_UPDATE_PUBKEY KIRARI_UPDATE_PUBKEY_BACKUP; do
    k="$(sed -n "s/^set($var \"\\([0-9a-f]*\\)\".*/\\1/p" "$cmake")"
    [ -z "$k" ] || keys+=("$k")
  done
fi
[ ${#keys[@]} -gt 0 ] || { echo "resign-manifest: no public key of the player" >&2; exit 1; }

# The archives named by the old manifest (address of each section).
named="$(sed -n 's/^url = "\(.*\)"$/\1/p' "$old" | sed 's|.*/||')"
[ -n "$named" ] || { echo "resign-manifest: the old manifest names no archive" >&2; exit 1; }

verified=0
for archive in "$dir"/kirari-*; do
  [ -f "$archive" ] || continue
  name="$(basename "$archive")"
  if ! grep -qxF "$name" <<<"$named"; then
    echo "$name: not in the old manifest, left aside"
    rm -f "$archive"
    continue
  fi
  ok=0
  for k in "${keys[@]}"; do
    if KIRARI_UPDATE_PUBKEY="$k" "$here/verify-download.sh" "$old" "$old_sig" "$archive" >/dev/null 2>&1; then ok=1; break; fi
  done
  [ "$ok" = 1 ] || { echo "::error::$name does not match the current manifest (signature, SHA-256 or size): archive replaced? No re-signing." >&2; exit 1; }
  echo "$name: matches the current manifest"
  verified=$((verified + 1))
done
# Each archive of the current manifest must be there: a manifest that lost one would remove it from installed
# players.
while IFS= read -r name; do
  [ -f "$dir/$name" ] || { echo "::error::$name is named by the current manifest but missing from the release" >&2; exit 1; }
done <<<"$named"
[ "$verified" -gt 0 ] || { echo "resign-manifest: no archive verified" >&2; exit 1; }

revoke=()
while read -r k; do [ -z "$k" ] || revoke+=(--revoke "$k"); done < <(sed -n 's/^revoked_keys *= *\[\(.*\)\].*/\1/p' "$old" | grep -oE '[0-9a-fA-F]{64}')

channel="$(sed -n 's/^channel = "\(.*\)"$/\1/p' "$old")"
"$here/sign-manifest.sh" "${revoke[@]}" "$version" "${channel:-stable}" "$dir" "$base" ${notes:+"$notes"}
