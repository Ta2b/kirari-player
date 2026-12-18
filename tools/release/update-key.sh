#!/usr/bin/env bash
# Writes the Ed25519 update private key (AJP_UPDATE_KEY secret, read from the UPDATE_KEY variable) into a PEM
# file that sign-file.sh and sign-manifest.sh read, then checks that it matches a public key compiled into the
# player (KIRARI_UPDATE_PUBKEY or KIRARI_UPDATE_PUBKEY_BACKUP of src/app/CMakeLists.txt).
#
#   UPDATE_KEY=<secret> tools/release/update-key.sh <file.pem>
#
# The secret is pasted by hand into GitHub's settings: a copy-paste easily damages a multi-line PEM. So,
# besides the PEM as is, these are accepted:
#   - CRLF line endings, spaces or quotes around, "\n" written out literally;
#   - the whole PEM file base64-encoded on one line ("base64 -w0 update-ed25519.pem");
#   - the base64 body alone, without the BEGIN and END lines;
#   - the 32-byte seed in hexadecimal (64 characters).
# On failure, the log says what was received (length, number of lines, header) without ever showing the key.
set -euo pipefail

[ $# -eq 1 ] || { sed -n '2,13p' "$0"; exit 2; }
out=$1
root="$(cd "$(dirname "$0")/../.." && pwd)"
raw=${UPDATE_KEY:-}
[ -n "$raw" ] || { echo "::error::secret AJP_UPDATE_KEY absent ou vide (docs/signature-des-releases.md)"; exit 1; }

umask 077
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

# Cleanup: CR, literal "\n", quotes and spaces around.
text="$(printf '%s' "$raw" | tr -d '\r' | sed 's/\\n/\n/g')"
text="$(printf '%s\n' "$text" | sed -e 's/^[[:space:]"'"'"']*//' -e 's/[[:space:]"'"'"']*$//' | sed '/^$/d')"
compact="$(printf '%s' "$text" | tr -d '[:space:]')"

pem_ok() { openssl pkey -in "$1" -noout >/dev/null 2>&1; }
wrap_pem() {  # corps base64 -> PEM PKCS#8
  { echo "-----BEGIN PRIVATE KEY-----"; printf '%s' "$1" | fold -w 64; echo; echo "-----END PRIVATE KEY-----"; } \
    | sed '/^$/d' > "$2"
}

found=""
# 1. A PEM (possibly on a single line, the line breaks lost when pasting).
if printf '%s' "$text" | grep -q -- '-----BEGIN'; then
  header="$(printf '%s' "$text" | grep -o -- '-----BEGIN [A-Z ]*-----' | head -1)"
  case "$header" in
    *"OPENSSH PRIVATE KEY"*) echo "::error::AJP_UPDATE_KEY est une clé OpenSSH (ssh-keygen) : il faut le fichier de « openssl genpkey -algorithm ed25519 »"; exit 1 ;;
    *"ENCRYPTED PRIVATE KEY"*) echo "::error::AJP_UPDATE_KEY est chiffrée par un mot de passe : il faut la clé en clair (openssl genpkey sans -aes)"; exit 1 ;;
    *"PUBLIC KEY"*) echo "::error::AJP_UPDATE_KEY contient la clé PUBLIQUE : il faut la clé privée (BEGIN PRIVATE KEY)"; exit 1 ;;
  esac
  printf '%s\n' "$text" > "$work/key.pem"
  if pem_ok "$work/key.pem"; then
    found=pem
  else
    body="$(printf '%s' "$compact" | sed -e 's/-----BEGIN[A-Z]*-----//' -e 's/-----END[A-Z]*-----//' \
      -e 's/-----BEGINPRIVATEKEY-----//' -e 's/-----ENDPRIVATEKEY-----//')"
    wrap_pem "$body" "$work/key.pem"
    pem_ok "$work/key.pem" && found="PEM aux sauts de ligne perdus"
  fi
# 2. The seed in hexadecimal.
elif printf '%s' "$compact" | grep -Eq '^[0-9a-fA-F]{64}$'; then
  # PKCS#8 DER prefix of an Ed25519 key, then the seed; without xxd (missing from some images). shellcheck
  # disable=SC2059
  printf "$(printf '302e020100300506032b657004220420%s' "$compact" | sed 's/../\\x&/g')" > "$work/key.der"
  openssl pkey -inform DER -in "$work/key.der" -out "$work/key.pem" 2>/dev/null && found="graine hexadécimale"
# 3. Base64: the whole PEM encoded, or the body alone.
elif printf '%s' "$compact" | grep -Eq '^[A-Za-z0-9+/=]+$'; then
  if printf '%s' "$compact" | base64 -d > "$work/decoded" 2>/dev/null && grep -q -- '-----BEGIN PRIVATE KEY' "$work/decoded"; then
    tr -d '\r' < "$work/decoded" > "$work/key.pem"
    pem_ok "$work/key.pem" && found="PEM encodé en base64"
  else
    wrap_pem "$compact" "$work/key.pem"
    pem_ok "$work/key.pem" && found="corps base64 sans en-têtes"
  fi
fi

if [ -z "$found" ]; then
  lines="$(printf '%s\n' "$raw" | wc -l)"
  first="$(printf '%s\n' "$raw" | head -1 | tr -d '\r')"
  case "$first" in -----*) shown="$first" ;; *) shown="(pas d'en-tête -----BEGIN)" ;; esac
  cr=non; printf '%s' "$raw" | grep -q $'\r' && cr=oui
  echo "::error::AJP_UPDATE_KEY illisible : ${#raw} caractères, $lines ligne(s), CR : $cr, première ligne : $shown. Attendu : le fichier de « openssl genpkey -algorithm ed25519 » (BEGIN PRIVATE KEY), ou sa version « base64 -w0 » (docs/signature-des-releases.md)."
  exit 1
fi

# Only Ed25519 keys fit.
openssl pkey -in "$work/key.pem" -noout -text 2>/dev/null | grep -qi 'ED25519' \
  || { echo "::error::AJP_UPDATE_KEY n'est pas une clé Ed25519"; exit 1; }

# The key must be one whose public key the player knows: otherwise it would refuse everything it signs.
# KIRARI_UPDATE_PUBKEY set: that one only; otherwise the active or backup one of src/app/CMakeLists.txt (the
# backup signs the manifest that revokes a stolen active key, sign-manifest.sh --revoke).
pub="$(openssl pkey -in "$work/key.pem" -pubout -outform DER | tail -c 32 | od -An -tx1 -v | tr -d ' \n')"
cmake_key() { sed -n "s/^set($1 \"\([0-9a-f]*\)\".*/\1/p" "$root/src/app/CMakeLists.txt"; }
if [ -n "${KIRARI_UPDATE_PUBKEY:-}" ]; then
  known=("$KIRARI_UPDATE_PUBKEY")
else
  known=("$(cmake_key KIRARI_UPDATE_PUBKEY)" "$(cmake_key KIRARI_UPDATE_PUBKEY_BACKUP)")
fi
# A public key that cannot be found (CMakeLists.txt rewritten, empty variable) is not "nothing to compare":
# without it the check says nothing any more, and the signature would go out with any key.
[ -n "${known[0]}" ] || { echo "::error::la clé publique du lecteur est illisible (KIRARI_UPDATE_PUBKEY, src/app/CMakeLists.txt) : contrôle impossible"; exit 1; }
role=""
for i in "${!known[@]}"; do
  if [ -n "${known[$i]}" ] && [ "$pub" = "${known[$i]}" ]; then
    if [ "$i" = 0 ]; then role=active; else role=secours; fi
  fi
done
if [ -z "$role" ]; then
  echo "::error::AJP_UPDATE_KEY ne correspond à aucune clé publique du lecteur : elle donne $pub, le lecteur attend ${known[*]} (KIRARI_UPDATE_PUBKEY, KIRARI_UPDATE_PUBKEY_BACKUP)"
  exit 1
fi

cp "$work/key.pem" "$out"
echo "clé de signature lue ($found), clé publique $pub ($role)"
