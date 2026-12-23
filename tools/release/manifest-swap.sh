#!/usr/bin/env bash
# The swap of the manifest of the "latest" release for the one just signed again (watch.yml, job "manifest").
# The new files are uploaded as manifest.toml.next and manifest.toml.sig.next, then each takes its place by a
# deletion and a renaming: a run stopped between the two leaves a new manifest with the old signature, which
# every player refuses, although its date of expiry is a good one.
#
#   tools/release/manifest-swap.sh state FOLDER      from the manifest files downloaded from the release: "whole"
#                                                    (signed), "interrupted" (to finish) or "broken"
#   tools/release/manifest-swap.sh finish REPO TAG   puts in place each .next file of the release (gh, a token
#                                                    that writes); one already in place is left alone
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"

signed() { "$here/verify-download.sh" --manifest-only "$1" "$2" >/dev/null 2>&1; }

case "${1:-} $#" in
  "state 2")
    manifest="$2/manifest.toml" sig="$2/manifest.toml.sig"
    if signed "$manifest" "$sig"; then echo whole; exit 0; fi
    # What the end of the swap would put in place.
    [ ! -f "$manifest.next" ] || manifest+=.next
    [ ! -f "$sig.next" ] || sig+=.next
    if signed "$manifest" "$sig"; then echo interrupted; else echo broken; fi
    ;;
  "finish 3")
    repo=$2 tag=$3
    assets="$(gh api "repos/$repo/releases/tags/$tag" --jq '.assets[] | "\(.id) \(.name)"')"
    id_of() { awk -v name="$1" '$2 == name { print $1 }' <<<"$assets"; }
    # The signature goes last: without it, a manifest would replace the signed one alone.
    [ -n "$(id_of manifest.toml.sig.next)" ] || { echo "::error::manifest.toml.sig.next missing from $tag" >&2; exit 1; }
    for name in manifest.toml manifest.toml.sig; do
      old="$(id_of "$name")"
      new="$(id_of "$name.next")"
      [ -n "$new" ] || continue
      [ -z "$old" ] || gh api -X DELETE "repos/$repo/releases/assets/$old" >/dev/null
      gh api -X PATCH "repos/$repo/releases/assets/$new" -f name="$name" >/dev/null
    done
    ;;
  *) sed -n '2,11p' "$0"; exit 2 ;;
esac
