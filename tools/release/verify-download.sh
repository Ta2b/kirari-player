#!/usr/bin/env bash
# Checks a downloaded archive against its release's signed manifest: the Ed25519 signature of manifest.toml
# for the player's public key, then the archive's SHA-256 and size as the manifest gives them. Only needs
# openssl and sha256sum (or shasum).
#
#   tools/release/verify-download.sh manifest.toml manifest.toml.sig kirari-linux-x64.tar.gz
#   tools/release/verify-download.sh --manifest-only manifest.toml manifest.toml.sig   (no archive checked)
#
# KIRARI_UPDATE_PUBKEY: the public key in hexadecimal (64 characters); by default the releases'
# (docs/verifying-releases.md). KIRARI_UPDATE_PUBKEY_BACKUP: the backup key, trusted too as the player trusts
# it (a manifest that revokes the active key is signed by it). The key that signed must not be in the
# manifest's revoked_keys; a manifest past its expires date gets a warning (the player refuses it). Exit 0 if
# everything matches, 1 otherwise.
set -euo pipefail

[ $# -eq 3 ] || { sed -n '2,14p' "$0"; exit 2; }
alone=0
if [ "$1" = --manifest-only ]; then alone=1; shift; fi
manifest=$1 sig=$2 archive=${3:-}
pub=${KIRARI_UPDATE_PUBKEY:-c09703350d91e8a6ebdb815bf27ec8b662e301c954aed52568da164258d45088}
backup=${KIRARI_UPDATE_PUBKEY_BACKUP:-5300ff802baa8ad547045edf4a02bf469e5837cc7ae7eee1b39980c876880e2a}
for key in "$pub" "$backup"; do
  [[ "$key" =~ ^[0-9a-f]{64}$ ]] || { echo "invalid public key: $key" >&2; exit 2; }
done

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
# SubjectPublicKeyInfo of an Ed25519 key: 12 fixed header bytes, then the 32 bytes of the key. Hexadecimal to
# bytes without xxd (missing from a minimal installation): \xHH read by printf.
unhex() { printf '%b' "$(tr -d ' \n' | sed 's/../\\x&/g')"; }
unhex < "$sig" > "$work/sig.bin"
signed_by=
for key in "$pub" "$backup"; do
  printf '302a300506032b6570032100%s' "$key" | unhex > "$work/pub.der"
  if openssl pkeyutl -verify -pubin -inkey "$work/pub.der" -keyform DER -rawin -in "$manifest" \
    -sigfile "$work/sig.bin" > /dev/null 2>&1; then
    signed_by=$key
    break
  fi
done
[ -n "$signed_by" ] || { echo "invalid manifest signature" >&2; exit 1; }
# revoked_keys = ["…", "…"], on one line (sign-manifest.sh).
if grep -E '^revoked_keys = ' "$manifest" | tr 'A-F' 'a-f' | grep -q "\"$signed_by\""; then
  echo "the key that signed this manifest is revoked by it" >&2
  exit 1
fi
expires=$(sed -n 's/^expires = "\([0-9-]*\)".*/\1/p' "$manifest")
if [ -n "$expires" ] && [[ "$(date -u +%F)" > "$expires" ]]; then
  echo "warning: this manifest expired on $expires; the player would refuse it (only the latest release has its manifest signed again)" >&2
fi

if [ "$alone" = 1 ]; then echo "manifest: signature verified, no archive checked"; exit 0; fi

name=$(basename "$archive")
# The manifest section whose address ends with the archive's name.
read -r want_sha want_size < <(awk -v name="$name" '
  /^\[/ { url = ""; sha = ""; size = "" }
  /^url = / { url = $3; gsub(/"/, "", url) }
  /^sha256 = / { sha = $3; gsub(/"/, "", sha) }
  /^size = / { size = $3 }
  url != "" && sha != "" && size != "" && url ~ ("/" name "$") { print sha, size; exit }
' "$manifest") || true
[ -n "${want_sha:-}" ] || { echo "$name missing from the manifest" >&2; exit 1; }

if command -v sha256sum > /dev/null; then got_sha=$(sha256sum "$archive" | cut -d' ' -f1)
else got_sha=$(shasum -a 256 "$archive" | cut -d' ' -f1); fi
got_size=$(wc -c < "$archive" | tr -d ' ')
if [ "$got_sha" != "$want_sha" ] || [ "$got_size" != "$want_size" ]; then
  echo "$name does not match the manifest (SHA-256 or size)" >&2
  exit 1
fi
echo "$name: signature and checksum verified"
