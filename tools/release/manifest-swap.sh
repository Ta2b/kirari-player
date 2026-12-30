#!/usr/bin/env bash
# The swap of a manifest already published for a new one: signed again (watch.yml, job "manifest"), or the test
# channel's at each release (test-channel.sh).
# The new files are uploaded as manifest.toml.next and manifest.toml.sig.next, then each takes its place by a
# deletion and a renaming: a run stopped between the two leaves a new manifest with the old signature, which
# every player refuses, although its date of expiry is a good one.
#
#   tools/release/manifest-swap.sh state FOLDER             from the manifest files downloaded from the release:
#                                                           "whole" (signed), "interrupted" (to finish) or "broken"
#   tools/release/manifest-swap.sh finish REPO TAG FOLDER   puts in place the .next files of the release (gh, a
#                                                           token that writes). FOLDER holds the same ones, just
#                                                           uploaded or just called "interrupted"; nothing is
#                                                           written if the release lists others or if they do
#                                                           not end in a signed manifest
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"

signed() { "$here/verify-download.sh" --manifest-only "$1" "$2" >/dev/null 2>&1; }

# What the swap puts in place from these files, a .next one before the other, is signed.
signed_at_the_end() {
  local manifest="$1/manifest.toml" sig="$1/manifest.toml.sig"
  [ ! -f "$manifest.next" ] || manifest+=.next
  [ ! -f "$sig.next" ] || sig+=.next
  signed "$manifest" "$sig"
}

case "${1:-} $#" in
  "state 2")
    if signed "$2/manifest.toml" "$2/manifest.toml.sig"; then echo whole
    elif signed_at_the_end "$2"; then echo interrupted
    else echo broken; fi
    ;;
  "finish 4")
    repo=$2 tag=$3 folder=$4
    signed_at_the_end "$folder" || { echo "::error::the manifest files of $folder do not end in a signed manifest" >&2; exit 1; }
    provisional="$(find "$folder" -maxdepth 1 -name 'manifest.toml*.next' -printf '%f\n' | sort)"
    [ -n "$provisional" ] || { echo "::error::no manifest to put in place in $folder" >&2; exit 1; }
    assets="$(gh api "repos/$repo/releases/tags/$tag" --jq '.assets[] | "\(.id) \(.name)"')"
    # A list that does not show yet a file just uploaded would put one in place without the other.
    listed="$(awk '$2 ~ /^manifest\.toml.*\.next$/ { print $2 }' <<<"$assets" | sort)"
    if [ "$listed" != "$provisional" ]; then
      echo "::error::$tag lists ${listed//$'\n'/ } instead of ${provisional//$'\n'/ }: nothing replaced" >&2
      exit 1
    fi
    id_of() { awk -v name="$1" '$2 == name { print $1 }' <<<"$assets"; }
    for name in manifest.toml manifest.toml.sig; do
      old="$(id_of "$name")"
      new="$(id_of "$name.next")"
      [ -n "$new" ] || continue   # put in place by the run that stopped
      [ -z "$old" ] || gh api -X DELETE "repos/$repo/releases/assets/$old" >/dev/null
      gh api -X PATCH "repos/$repo/releases/assets/$new" -f name="$name" >/dev/null
    done
    ;;
  *) sed -n '2,14p' "$0"; exit 2 ;;
esac
