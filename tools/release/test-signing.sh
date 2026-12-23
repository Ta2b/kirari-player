#!/usr/bin/env bash
# The revocation procedure end to end, with two throwaway pairs: update-key.sh accepts the backup key,
# sign-manifest.sh --revoke writes revoked_keys before signing, and the signature covers the line. Run by CI
# (rules.yml). Only needs openssl.
#
#   tools/release/test-signing.sh
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
fail() { echo "test-signing: $*" >&2; exit 1; }
pub_of() { openssl pkey -in "$1" -pubout -outform DER | tail -c 32 | od -An -tx1 -v | tr -d ' \n'; }

openssl genpkey -algorithm ed25519 -out "$work/active.pem" 2>/dev/null
openssl genpkey -algorithm ed25519 -out "$work/backup.pem" 2>/dev/null
active="$(pub_of "$work/active.pem")"
backup="$(pub_of "$work/backup.pem")"
# The versioned list of revoked keys, here a throwaway one that already lists the keys revoked below.
export KIRARI_REVOKED_KEYS="$work/revoked-keys.txt"
printf '# test list\n%s\n%s\n' "$active" "$(printf '1%.0s' {1..64})" > "$KIRARI_REVOKED_KEYS"

# update-key.sh: the requested key passes, another does not.
KIRARI_UPDATE_PUBKEY="$backup" UPDATE_KEY="$(cat "$work/backup.pem")" "$here/update-key.sh" "$work/key.pem" >/dev/null \
  || fail "update-key.sh refuses the requested backup key"
if KIRARI_UPDATE_PUBKEY="$backup" UPDATE_KEY="$(cat "$work/active.pem")" "$here/update-key.sh" "$work/x.pem" >/dev/null 2>&1; then
  fail "update-key.sh accepts a key that is not the requested one"
fi
# A key damaged by its pasting: refused with what was received, and never the key itself.
body="$(sed '/^-----/d' "$work/active.pem" | tr -d '\n')"
refused_key() {  # received-text
  if out=$(KIRARI_UPDATE_PUBKEY="$active" UPDATE_KEY="$1" "$here/update-key.sh" "$work/x.pem" 2>&1); then
    fail "update-key.sh accepts a damaged key"
  fi
  grep -q "AJP_UPDATE_KEY unreadable" <<<"$out" || fail "no reason for a damaged key: '$out'"
  if grep -qF "${body:0:16}" <<<"$out"; then fail "update-key.sh shows the key in its error"; fi
}
refused_key "$(sed 's/^-----BEGIN PRIVATE KEY-----/-----BEGIN PRIVATE KEY----/' "$work/active.pem")"
refused_key "-----BEGIN PRIVATE KEY-----${body:1}-----END PRIVATE KEY-----"
refused_key "-----BEGIN PRIVATE KEY----$body-----END PRIVATE KEY-----"

# The backup manifest: signed by the backup key, it revokes the active one.
mkdir -p "$work/rel"
printf 'archive' > "$work/rel/kirari-linux-x64.tar.gz"
AJP_UPDATE_KEY="$work/key.pem" "$here/sign-manifest.sh" --revoke "$(printf '%s' "$active" | tr 'a-f' 'A-F')" \
  9.9.9 stable "$work/rel" https://example.invalid/v9.9.9 >/dev/null
manifest="$work/rel/manifest.toml"
grep -qx "revoked_keys = \[\"$active\", \"$(printf '1%.0s' {1..64})\"\]" "$manifest" || fail "revoked_keys missing or malformed: $(cat "$manifest")"
# Before the first section, otherwise the player would read it inside [linux-x64].
[ "$(grep -n '^revoked_keys' "$manifest" | cut -d: -f1)" -lt "$(grep -n '^\[' "$manifest" | head -1 | cut -d: -f1)" ] \
  || fail "revoked_keys after a section"
KIRARI_UPDATE_PUBKEY="$backup" "$here/verify-download.sh" "$manifest" "$manifest.sig" "$work/rel/kirari-linux-x64.tar.gz" \
  >/dev/null || fail "the backup signature does not verify the manifest"
if KIRARI_UPDATE_PUBKEY="$active" "$here/verify-download.sh" "$manifest" "$manifest.sig" \
  "$work/rel/kirari-linux-x64.tar.gz" >/dev/null 2>&1; then
  fail "the backup manifest verifies with the active key"
fi
# The line added afterwards would invalidate the signature: it is indeed covered.
sed -i '/^revoked_keys/d' "$manifest"
if KIRARI_UPDATE_PUBKEY="$backup" "$here/verify-download.sh" "$manifest" "$manifest.sig" \
  "$work/rel/kirari-linux-x64.tar.gz" >/dev/null 2>&1; then
  fail "the signature does not cover revoked_keys"
fi
# verify-download.sh trusts the backup key beside the active one, as the player does.
AJP_UPDATE_KEY="$work/key.pem" "$here/sign-manifest.sh" --revoke "$active" 9.9.9 stable "$work/rel" \
  https://example.invalid/v9.9.9 >/dev/null
KIRARI_UPDATE_PUBKEY="$active" KIRARI_UPDATE_PUBKEY_BACKUP="$backup" "$here/verify-download.sh" "$manifest" \
  "$manifest.sig" "$work/rel/kirari-linux-x64.tar.gz" >/dev/null || fail "the backup key is not trusted"
# A manifest signed by a key it revokes is refused (a stolen active key cannot pass that way).
mkdir -p "$work/self"
printf 'archive' > "$work/self/kirari-linux-x64.tar.gz"
AJP_UPDATE_KEY="$work/active.pem" "$here/sign-manifest.sh" --revoke "$active" 9.9.9 stable "$work/self" \
  https://example.invalid/v9.9.9 >/dev/null
if out=$(KIRARI_UPDATE_PUBKEY="$active" KIRARI_UPDATE_PUBKEY_BACKUP="$backup" "$here/verify-download.sh" \
  "$work/self/manifest.toml" "$work/self/manifest.toml.sig" "$work/self/kirari-linux-x64.tar.gz" 2>&1); then
  fail "a manifest signed by a key it revokes verifies"
fi
grep -q revoked <<<"$out" || fail "no reason for the revoked key: $out"
# An archive the manifest does not name: refused with its reason, not silently.
printf 'other' > "$work/self/other.zip"
if out=$(KIRARI_UPDATE_PUBKEY="$active" KIRARI_UPDATE_PUBKEY_BACKUP="$backup" "$here/verify-download.sh" "$work/rel/manifest.toml" \
  "$work/rel/manifest.toml.sig" "$work/self/other.zip" 2>&1); then
  fail "an archive missing from the manifest verifies"
fi
grep -q "missing from the manifest" <<<"$out" || fail "no reason for an archive missing from the manifest: $out"
# A malformed key is refused before any signature.
if AJP_UPDATE_KEY="$work/key.pem" "$here/sign-manifest.sh" --revoke abc 9.9.9 stable "$work/rel" x >/dev/null 2>&1; then
  fail "--revoke accepts a malformed key"
fi
# A revocation outlives the manifest that made it: the next release, signed as release.yml does (no option),
# still carries it.
mkdir -p "$work/next"
printf 'archive' > "$work/next/kirari-linux-x64.tar.gz"
AJP_UPDATE_KEY="$work/key.pem" "$here/sign-manifest.sh" 9.9.10 stable "$work/next" https://example.invalid/v9.9.10 >/dev/null
grep -q "^revoked_keys = \[.*\"$active\"" "$work/next/manifest.toml" ||
  fail "a release after a revocation lost revoked_keys: $(cat "$work/next/manifest.toml")"
# A --revoke key the versioned list does not hold would be lost by the next release: refused.
if out=$(AJP_UPDATE_KEY="$work/key.pem" "$here/sign-manifest.sh" --revoke "$(printf '2%.0s' {1..64})" 9.9.9 stable \
  "$work/next" x 2>&1); then
  fail "--revoke accepts a key missing from revoked-keys.txt"
fi
grep -q "add it there first" <<<"$out" || fail "no reason for a key missing from revoked-keys.txt: $out"
# The repository's own list is well formed: a release signs with it.
KIRARI_REVOKED_KEYS="$here/revoked-keys.txt" AJP_UPDATE_KEY="$work/key.pem" "$here/sign-manifest.sh" 9.9.10 stable \
  "$work/next" https://example.invalid/v9.9.10 >/dev/null || fail "tools/release/revoked-keys.txt is not readable"
echo "test-signing: revocation by the backup key verified"

# Re-signing only signs what the old manifest names, with the same bytes. The active key signs here: the list
# only revokes another one.
export KIRARI_REVOKED_KEYS="$work/revoked-other.txt"
printf '%s\n' "$(printf '1%.0s' {1..64})" > "$KIRARI_REVOKED_KEYS"
resign() {  # folder
  KIRARI_UPDATE_PUBKEYS="$active" AJP_UPDATE_KEY="$work/active.pem" "$here/resign-manifest.sh" 9.9.9 "$1" https://example.invalid/v9.9.9
}
mkdir -p "$work/r1"
printf 'archive' > "$work/r1/kirari-linux-x64.tar.gz"
AJP_UPDATE_KEY="$work/active.pem" "$here/sign-manifest.sh" --revoke "$(printf '1%.0s' {1..64})" 9.9.9 stable "$work/r1" \
  https://example.invalid/v9.9.9 >/dev/null
cp -r "$work/r1" "$work/r2" && cp -r "$work/r1" "$work/r3"
printf 'macos' > "$work/r1/kirari-macos-arm64.zip"   # leftover of a trial, missing from the old manifest
resign "$work/r1" >/dev/null || fail "re-signing conforming archives fails"
grep -q 'macos' "$work/r1/manifest.toml" && fail "re-signing took in an archive the old manifest does not name"
grep -q "^revoked_keys = \[.*\"$(printf '1%.0s' {1..64})\"" "$work/r1/manifest.toml" || fail "revoked_keys lost when re-signing"
KIRARI_UPDATE_PUBKEY="$active" "$here/verify-download.sh" "$work/r1/manifest.toml" "$work/r1/manifest.toml.sig" \
  "$work/r1/kirari-linux-x64.tar.gz" >/dev/null || fail "the re-signed manifest does not verify"
printf 'replaced' > "$work/r2/kirari-linux-x64.tar.gz"   # archive changed since the signature
if resign "$work/r2" >/dev/null 2>&1; then fail "re-signing launders a replaced archive"; fi
rm "$work/r3/kirari-linux-x64.tar.gz"
if resign "$work/r3" >/dev/null 2>&1; then fail "re-signing accepts that an archive of the manifest is missing"; fi
echo "test-signing: re-signing verified"
