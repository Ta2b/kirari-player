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
printf 'macos' > "$work/r1/kirari-macos-arm64-beta.zip"   # leftover of a trial, missing from the old manifest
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

# The swap in the release, stopped anywhere, leaves something the next pass finishes: a new manifest with the
# old signature is refused by every player. A fake gh keeps the assets in a folder, "<id> <name>" per file,
# stops after the number of calls that write given by GH_STOP, and leaves GH_LATE out of its list.
mkdir -p "$work/bin" "$work/old" "$work/new"
cat > "$work/bin/gh" <<'GH'
#!/usr/bin/env bash
set -euo pipefail
[ "$1" = api ] && shift
write() { local n; n=$(($(cat "$GH_DIR.writes") + 1)); echo "$n" > "$GH_DIR.writes"; [ "$n" -le "${GH_STOP:-99}" ] || { echo "HTTP 502" >&2; exit 1; }; }
case "$1" in
  repos/o/r/releases/tags/*) ls "$GH_DIR" | grep -v " ${GH_LATE:-nothing}\$" ;;
  -X)
    id="${3##*/}"; old="$(ls "$GH_DIR" | grep "^$id ")"
    write
    if [ "$2" = DELETE ]; then rm "$GH_DIR/$old"; else
      name="${5#name=}"
      ! ls "$GH_DIR" | grep -q " $name\$" || { echo "already_exists" >&2; exit 1; }
      mv "$GH_DIR/$old" "$GH_DIR/$id $name"
    fi ;;
  *) echo "unexpected: gh $*" >&2; exit 1 ;;
esac
GH
chmod +x "$work/bin/gh"
swap() { PATH="$work/bin:$PATH" KIRARI_UPDATE_PUBKEY="$active" KIRARI_UPDATE_PUBKEY_BACKUP="$backup" "$here/manifest-swap.sh" "$@"; }
for age in old new; do
  printf 'archive' > "$work/$age/kirari-linux-x64.tar.gz"
  AJP_UPDATE_KEY="$work/active.pem" "$here/sign-manifest.sh" 9.9.9 stable "$work/$age" "https://example.invalid/$age" >/dev/null
done
release() {  # folder: the old pair in place, the new one uploaded beside it
  rm -rf "$1" && mkdir -p "$1"
  cp "$work/old/manifest.toml" "$1/1 manifest.toml" && cp "$work/old/manifest.toml.sig" "$1/2 manifest.toml.sig"
  cp "$work/new/manifest.toml" "$1/3 manifest.toml.next" && cp "$work/new/manifest.toml.sig" "$1/4 manifest.toml.sig.next"
  echo 0 > "$1.writes"
}
mkdir "$work/staged"   # what the run that signs again has just uploaded
cp "$work/new/manifest.toml" "$work/staged/manifest.toml.next" && cp "$work/new/manifest.toml.sig" "$work/staged/manifest.toml.sig.next"
downloaded() {  # assets-folder: its files under their own names, as gh release download writes them
  rm -rf "$1.dl" && mkdir "$1.dl"
  for f in "$1"/*; do cp "$f" "$1.dl/${f##* }"; done
  echo "$1.dl"
}
for stop in 0 1 2 3; do
  assets="$work/assets$stop"
  release "$assets"
  if GH_DIR="$assets" GH_STOP=$stop swap finish o/r v9.9.9 "$work/staged" >/dev/null 2>&1; then fail "a swap stopped after $stop writes says it is done"; fi
  state="$(swap state "$(downloaded "$assets")")"
  want=interrupted; [ "$stop" -gt 0 ] || want=whole   # nothing done yet: the old pair still serves
  [ "$state" = "$want" ] || fail "a swap stopped after $stop writes: \"$state\" instead of \"$want\""
  GH_DIR="$assets" swap finish o/r v9.9.9 "$assets.dl" >/dev/null || fail "the swap stopped after $stop writes is not finished"
  [ "$(swap state "$(downloaded "$assets")")" = whole ] || fail "the swap finished after $stop writes leaves an unsigned manifest"
  cmp -s "$assets.dl/manifest.toml" "$work/new/manifest.toml" || fail "the swap finished after $stop writes leaves the old manifest"
  [ "$(ls "$assets" | wc -l)" = 2 ] || fail "the swap finished after $stop writes leaves provisional files: $(ls "$assets")"
done
# Nothing is touched without anything to put in place, or with a signature that belongs to neither manifest.
untouched() {  # assets-folder folder what
  local before; before="$(cd "$1" && cksum -- *)"
  if GH_DIR="$1" swap finish o/r v9.9.9 "$2" >/dev/null 2>&1; then fail "$3 says it is done"; fi
  [ "$(cd "$1" && cksum -- *)" = "$before" ] || fail "$3 changes the release: $(ls "$1")"
}
untouched "$work/assets0" "$work/assets0.dl" "a swap without a file to put in place"
mkdir "$work/broken" && cp "$work/new/manifest.toml" "$work/old/manifest.toml.sig" "$work/broken/"
[ "$(swap state "$work/broken")" = broken ] || fail "a manifest with the signature of another one is not called broken"
cp "$work/r1/manifest.toml.sig" "$work/broken/manifest.toml.sig.next"
[ "$(swap state "$work/broken")" = broken ] || fail "a provisional signature of another manifest is taken for the end of a swap"
# A file without the other goes nowhere, whether it was not uploaded or GitHub does not list it yet: the pair
# in place would be lost.
for name in manifest.toml.next manifest.toml.sig.next; do
  release "$work/half"
  GH_LATE=$name untouched "$work/half" "$work/staged" "a swap whose $name is not listed"
  rm "$work/half/"*" $name"
  untouched "$work/half" "$work/staged" "a swap whose $name was not uploaded"
  untouched "$work/half" "$(downloaded "$work/half")" "a swap of the only file beside $name"
  [ "$(swap state "$work/half.dl")" = whole ] || fail "a swap without $name broke the pair in place"
done
# The signature already in place with the old manifest: the new manifest alone finishes the swap.
release "$work/late" && rm "$work/late/2 manifest.toml.sig" && mv "$work/late/4 manifest.toml.sig.next" "$work/late/4 manifest.toml.sig"
[ "$(swap state "$(downloaded "$work/late")")" = interrupted ] || fail "a new signature in place before its manifest is not to finish"
GH_DIR="$work/late" swap finish o/r v9.9.9 "$work/late.dl" >/dev/null || fail "a new signature in place before its manifest is not finished"
[ "$(swap state "$(downloaded "$work/late")")" = whole ] || fail "a new signature in place before its manifest stays without it"
echo "test-signing: an interrupted swap of the manifest is finished"

# The test channel (test-channel.sh): created by the first publication, moved forward by the next ones, the
# final version after its pre-releases, never back. This gh adds the release commands to the one above.
mkdir "$work/bin-channel"
cat > "$work/bin-channel/gh" <<GH
#!/usr/bin/env bash
set -euo pipefail
swap_gh="$work/bin/gh"
GH
cat >> "$work/bin-channel/gh" <<'GH'
case "$1 ${2:-}" in
  "release view")
    [ -d "$GH_DIR" ] || { echo "release not found" >&2; exit 1; }
    case "$*" in *"--json assets"*) ls "$GH_DIR" | sed 's/^[0-9]* //' ;; esac ;;
  "release create")
    [[ "$*" == *--prerelease*--latest=false* ]] || { echo "the test channel would become latest" >&2; exit 1; }
    mkdir "$GH_DIR"; echo 0 > "$GH_DIR.writes" ;;
  "release download") cp "$GH_DIR"/*" manifest.toml" "$7/manifest.toml" ;;
  "release upload")
    for file in "${@:7}"; do
      rm -f "$GH_DIR"/*" ${file##*/}"
      id="$(($(cat "$GH_DIR.ids" 2>/dev/null || echo 0) + 1))"; echo "$id" > "$GH_DIR.ids"
      cp "$file" "$GH_DIR/$id ${file##*/}"
    done ;;
  *) exec "$swap_gh" "$@" ;;
esac
GH
chmod +x "$work/bin-channel/gh"
channel="$work/channel"
publish() {  # version: signed, then given to the channel
  rm -rf "$work/pub" && mkdir "$work/pub" && printf 'archive' > "$work/pub/kirari-linux-x64.tar.gz"
  AJP_UPDATE_KEY="$work/active.pem" "$here/sign-manifest.sh" "$1" test "$work/pub" "https://example.invalid/v$1" >/dev/null
  GH_DIR="$channel" PATH="$work/bin-channel:$PATH" KIRARI_UPDATE_PUBKEY="$active" KIRARI_UPDATE_PUBKEY_BACKUP="$backup" \
    "$here/test-channel.sh" o/r "$1" "$work/pub" >/dev/null
}
while read -r version held; do
  publish "$version" || fail "the test channel refuses $version"
  [ "$(swap state "$(downloaded "$channel")")" = whole ] || fail "the test channel holds an unsigned manifest after $version"
  grep -qx "version = \"$held\"" "$channel.dl/manifest.toml" || fail "the test channel does not hold $held after $version"
  [ "$(ls "$channel" | wc -l)" = 2 ] || fail "the test channel keeps provisional files after $version: $(ls "$channel")"
done <<'VERSIONS'
1.2.0-rc.9 1.2.0-rc.9
1.2.0-rc.10 1.2.0-rc.10
1.2.0-rc.10 1.2.0-rc.10
1.2.0-rc.9 1.2.0-rc.10
1.2.0 1.2.0
1.2.0-rc.11 1.2.0
1.2.1-rc.1 1.2.1-rc.1
VERSIONS
echo "test-signing: the test channel follows the newest version"
