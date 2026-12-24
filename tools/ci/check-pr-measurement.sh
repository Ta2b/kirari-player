#!/usr/bin/env bash
# A branch that touches src/gpu or src/kernels cites its proof in one of its commit messages (PR template:
# .github/pull_request_template.md), as a structured line, checked by its form:
#   Measurement: <command> <before> -> <after> on <card>   two values with their unit (ms, us, µs, fps, %)
#   Parity: pass <n> cases on <card>                       ctest -L parity, n at least 1
#   Witness: <64 hex>                                      bit-identical image fingerprint (sha256), or the
#                                                          fingerprint of the unchanged code tokens of a move
# A keyword alone ("bench", "parity not run yet", "3 users") proves nothing and is refused. No CI job runs a
# native kernel (the cuda job only compiles): this line is the only barrier before a merge. On main, or
# without main's history, nothing to do.
set -euo pipefail
cd "$(dirname "$0")/../.."
base_ref="${KIRARI_BASE_REF:-origin/main}"
if ! git rev-parse --verify -q "$base_ref" >/dev/null; then
  git fetch -q --no-tags origin main 2>/dev/null || { echo "measurement: no $base_ref, check skipped"; exit 0; }
fi
base=$(git merge-base HEAD "$base_ref" 2>/dev/null) || { echo "measurement: history too short, check skipped"; exit 0; }
if [[ "$base" == "$(git rev-parse HEAD)" ]]; then
  echo "measurement: nothing beyond $base_ref"
  exit 0
fi
touched=$(git diff --name-only "$base" HEAD -- src/gpu src/kernels)
if [[ -z "$touched" ]]; then
  echo "measurement: neither src/gpu nor src/kernels touched"
  exit 0
fi
# The log is read in full first: under pipefail, a grep -q that exits at the first match closes the pipe, git
# log dies of SIGPIPE and the test failed on a branch with a long history (measurement cited all the same).
messages=$(git log --format=%B "$base..HEAD")
value='[0-9]+([.,][0-9]+)? ?(ms|us|µs|fps|%)'
measurement="^Measurement: +[^ ].* ${value} *(->|→) *${value} +on +[^ ]+"
parity='^Parity: +pass(ed)? +0*[1-9][0-9]* +(cases?|tests?) +on +[^ ]+'
witness='^Witness: +[0-9a-f]{64}([^0-9a-f]|$)'
if grep -qE "$measurement|$parity|$witness" <<<"$messages"; then
  echo "measurement: cited"
  exit 0
fi
printf '%s\n' "$touched"
echo "::error::src/gpu or src/kernels changed without a measurement cited in the commit messages: one line" \
  "\"Measurement: <command> <before> -> <after> on <card>\", \"Parity: pass <n> cases on <card>\" or" \
  "\"Witness: <64 hex fingerprint>\""
exit 1
