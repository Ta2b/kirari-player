#!/usr/bin/env bash
# Signs a file with the Ed25519 update key: writes <file>.sig, the signature in hexadecimal on one line, which
# the player checks (manifest.toml).
#
#   AJP_UPDATE_KEY=<PEM private key> tools/release/sign-file.sh <file>
set -euo pipefail

[ $# -eq 1 ] || { sed -n '2,5p' "$0"; exit 2; }
file=$1
key=${AJP_UPDATE_KEY:?AJP_UPDATE_KEY : chemin de la clé privée Ed25519 (PEM)}
openssl pkeyutl -sign -inkey "$key" -rawin -in "$file" -out "$file.sig.bin"
# Hexadecimal without xxd (missing from some images): od, then a single line.
od -An -tx1 -v "$file.sig.bin" | tr -d ' \n' > "$file.sig"
echo >> "$file.sig"
rm -f "$file.sig.bin"
