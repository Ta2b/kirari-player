#!/usr/bin/env bash
# Writes and signs the update manifest of a release (src/core/update_manifest.h).
#
#   AJP_UPDATE_KEY=/path/kirari-update-key.pem tools/release/sign-manifest.sh [--revoke PUBLIC-KEY]... \
#       VERSION CHANNEL ARCHIVE-FOLDER BASE-URL [NOTES-URL]
#
#   --revoke  public key (64 hexadecimal digits) written into revoked_keys BEFORE signing: the stolen
#             or lost key that players must no longer trust. It must be listed in revoked-keys.txt, whose
#             keys every manifest carries, with or without --revoke (KIRARI_REVOKED_KEYS names another
#             list, for the tests).
#   VERSION   0.5.0 (or 0.5.0-rc.1)             CHANNEL stable, or test for a pre-release (for the reader: the player
#                                               tells the channels apart by their address, test-channel.sh)
#   FOLDER    contains kirari-linux-x64.tar.gz, kirari-windows-x64.zip, kirari-macos-arm64-beta.zip, and the files users
#             take in practice, kirari-linux-x86_64.AppImage and kirari-windows-x64-setup.exe (those that
#             exist); the player installs the one that matches its copy (update_install.h), the setup's
#             copy from the zip
#   BASE-URL  https://github.com/Ta2b/kirari-player/releases/download/v0.5.0
# Produces FOLDER/manifest.toml and FOLDER/manifest.toml.sig (Ed25519, hexadecimal), to attach to the release.
#
# The private key is never in the repository. To create it once and derive the public key to compile in
# (-DKIRARI_UPDATE_PUBKEY=…):
#   openssl genpkey -algorithm ed25519 -out kirari-update-key.pem
#   openssl pkey -in kirari-update-key.pem -pubout -outform DER | tail -c 32 | xxd -p -c 64
set -euo pipefail

revoke=()
while [ $# -gt 0 ] && [ "$1" = --revoke ]; do
  [ $# -ge 2 ] || { echo "--revoke: public key expected" >&2; exit 2; }
  hex=$(printf '%s' "$2" | tr 'A-F' 'a-f')
  [[ "$hex" =~ ^[0-9a-f]{64}$ ]] || { echo "--revoke: $2 is not a public key of 64 hexadecimal digits" >&2; exit 2; }
  revoke+=("$hex")
  shift 2
done
[ $# -ge 4 ] || { sed -n '2,18p' "$0"; exit 2; }
# The versioned list: a revocation stays in every later manifest.
revoked_list="${KIRARI_REVOKED_KEYS:-$(dirname "$0")/revoked-keys.txt}"
[ -f "$revoked_list" ] || { echo "revoked keys list missing: $revoked_list" >&2; exit 2; }
listed=()
while IFS= read -r line; do
  line="${line%$'\r'}"
  case "$line" in ''|\#*) continue;; esac
  hex=$(printf '%s' "$line" | tr 'A-F' 'a-f')
  [[ "$hex" =~ ^[0-9a-f]{64}$ ]] || { echo "$revoked_list: $line is not a public key of 64 hexadecimal digits" >&2; exit 2; }
  listed+=("$hex")
done < "$revoked_list"
for hex in "${revoke[@]}"; do
  printf '%s\n' "${listed[@]}" | grep -qxF "$hex" ||
    { echo "--revoke: $hex is not in $revoked_list: add it there first, so that every later release keeps it" >&2; exit 2; }
done
revoke=("${listed[@]}")
version=$1 channel=$2 dir=$3 base=$4 notes=${5:-}
key=${AJP_UPDATE_KEY:?AJP_UPDATE_KEY: path of the Ed25519 private key (PEM)}

out="$dir/manifest.toml"
{
  echo "version = \"$version\""
  echo "channel = \"$channel\""
  echo "date = \"$(date -u +%F)\""
  # Beyond that, the player refuses the manifest (an old one cannot be replayed): re-sign before.
  echo "expires = \"$(date -u -d '+120 days' +%F)\""
  [ -n "$notes" ] && echo "notes_url = \"$notes\""
  # Before the first section: a TOML key written after [linux-x64] would be read inside the section.
  if [ ${#revoke[@]} -gt 0 ]; then
    printf 'revoked_keys = ['
    sep=""
    for hex in "${revoke[@]}"; do printf '%s"%s"' "$sep" "$hex"; sep=", "; done
    printf ']\n'
  fi
  for entry in "linux-x64:kirari-linux-x64.tar.gz" "windows-x64:kirari-windows-x64.zip" "macos-arm64:kirari-macos-arm64-beta.zip" \
  "linux-appimage:kirari-linux-x86_64.AppImage" "windows-setup:kirari-windows-x64-setup.exe" \
  "macos-dmg:kirari-macos-arm64-beta.dmg"; do
    section=${entry%%:*} file=${entry#*:}
    [ -f "$dir/$file" ] || continue
    echo "[$section]"
    echo "url = \"$base/$file\""
    echo "sha256 = \"$(sha256sum "$dir/$file" | cut -d' ' -f1)\""
    echo "size = $(stat -c %s "$dir/$file")"
  done
} > "$out"

"$(dirname "$0")/sign-file.sh" "$out"
echo "manifest: $out"
echo "signature: $out.sig"
