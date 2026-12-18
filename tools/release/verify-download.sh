#!/usr/bin/env bash
# Checks a downloaded archive against its release's signed manifest: the Ed25519 signature of manifest.toml
# for the player's public key, then the archive's SHA-256 and size as the manifest gives them. Only needs
# openssl and sha256sum (or shasum).
#
#   tools/release/verify-download.sh manifest.toml manifest.toml.sig kirari-linux-x64.tar.gz
#
# KIRARI_UPDATE_PUBKEY: the public key in hexadecimal (64 characters); by default the releases'
# (docs/verifying-releases.md). Exit 0 if everything matches, 1 otherwise.
set -euo pipefail

[ $# -eq 3 ] || { sed -n '2,10p' "$0"; exit 2; }
manifest=$1 sig=$2 archive=$3
pub=${KIRARI_UPDATE_PUBKEY:-c09703350d91e8a6ebdb815bf27ec8b662e301c954aed52568da164258d45088}
[[ "$pub" =~ ^[0-9a-f]{64}$ ]] || { echo "clé publique invalide : $pub" >&2; exit 2; }

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
# SubjectPublicKeyInfo of an Ed25519 key: 12 fixed header bytes, then the 32 bytes of the key. Hexadecimal to
# bytes without xxd (missing from a minimal installation): \xHH read by printf.
unhex() { printf '%b' "$(tr -d ' \n' | sed 's/../\\x&/g')"; }
printf '302a300506032b6570032100%s' "$pub" | unhex > "$work/pub.der"
unhex < "$sig" > "$work/sig.bin"
if ! openssl pkeyutl -verify -pubin -inkey "$work/pub.der" -keyform DER -rawin -in "$manifest" \
  -sigfile "$work/sig.bin" > /dev/null 2>&1; then
  echo "signature du manifeste invalide" >&2
  exit 1
fi

name=$(basename "$archive")
# The manifest section whose address ends with the archive's name.
read -r want_sha want_size < <(awk -v name="$name" '
  /^\[/ { url = ""; sha = ""; size = "" }
  /^url = / { url = $3; gsub(/"/, "", url) }
  /^sha256 = / { sha = $3; gsub(/"/, "", sha) }
  /^size = / { size = $3 }
  url != "" && sha != "" && size != "" && url ~ ("/" name "$") { print sha, size; exit }
' "$manifest")
[ -n "${want_sha:-}" ] || { echo "$name absent du manifeste" >&2; exit 1; }

if command -v sha256sum > /dev/null; then got_sha=$(sha256sum "$archive" | cut -d' ' -f1)
else got_sha=$(shasum -a 256 "$archive" | cut -d' ' -f1); fi
got_size=$(wc -c < "$archive" | tr -d ' ')
if [ "$got_sha" != "$want_sha" ] || [ "$got_size" != "$want_size" ]; then
  echo "$name ne correspond pas au manifeste (SHA-256 ou taille)" >&2
  exit 1
fi
echo "$name : signature et empreinte vérifiées"
