#!/usr/bin/env bash
# Each third-party action of the workflows is pinned by its full SHA: a tag moved by the action's author does
# not change what runs here. Dependabot proposes the updates. And each checkout leaves the token off the disk
# (persist-credentials: false), where any script or pip dependency of the job could read it, unless a comment
# in the step says why it keeps it ("Keeps the token": a job that pushes).
set -euo pipefail
cd "$(dirname "$0")/../.."
bad=$(grep -nE '^\s*-?\s*uses:\s*' .github/workflows/*.yml | grep -vE 'uses:\s*\./' | grep -vE '@[0-9a-f]{40}(\s|$)' || true)
if [ -n "$bad" ]; then
  echo "actions not pinned by SHA:" >&2
  echo "$bad" >&2
  exit 1
fi
# A checkout step runs until the next step ("- " at the same indentation) or the end of the job.
kept=$(awk '
  function judge() { if (open && !ok) print where; open = 0 }
  FNR == 1 { judge() }
  /^[[:space:]]*-[[:space:]]*uses:[[:space:]]*actions\/checkout@/ {
    judge(); open = 1; ok = 0; where = FILENAME ":" FNR; match($0, /^[[:space:]]*/); indent = RLENGTH; next
  }
  open {
    match($0, /^[[:space:]]*/)
    if ((RLENGTH <= indent && $0 ~ /^[[:space:]]*-/) || (RLENGTH < indent && $0 ~ /[^[:space:]]/)) judge()
    else if ($0 ~ /persist-credentials:[[:space:]]*false/ || $0 ~ /# Keeps the token/) ok = 1
  }
  END { judge() }
' .github/workflows/*.yml)
if [ -n "$kept" ]; then
  echo "checkout that keeps the token on disk (persist-credentials: false, or a \"# Keeps the token\" comment):" >&2
  echo "$kept" >&2
  exit 1
fi
