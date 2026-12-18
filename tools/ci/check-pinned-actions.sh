#!/usr/bin/env bash
# Each third-party action of the workflows is pinned by its full SHA: a tag moved by the action's author does
# not change what runs here. Dependabot proposes the updates.
set -euo pipefail
cd "$(dirname "$0")/../.."
bad=$(grep -nE '^\s*-?\s*uses:\s*' .github/workflows/*.yml | grep -vE 'uses:\s*\./' | grep -vE '@[0-9a-f]{40}(\s|$)' || true)
if [ -n "$bad" ]; then
  echo "actions non épinglées par SHA :" >&2
  echo "$bad" >&2
  exit 1
fi
