#!/usr/bin/env bash
# A branch that touches src/gpu or src/kernels cites a measurement in one of its commit messages (PR template:
# .github/pull_request_template.md): a time, a bench (pr_bench, nsys, ncu), a parity, or, for a move without a
# change of computation, the witness (bit-identical image fingerprint). Light on purpose: it asks for a
# measurement to be stated, not for it to be good. On main, or without main's history, nothing to do.
set -euo pipefail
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
if grep -qiE 'measur|mesur|pr_bench|nsys|ncu|bench|banc|parit|witness|t(e|é)moin|[0-9]+([,.][0-9]+)? ?(ms|µs|us|dB|%)' <<<"$messages"; then
  echo "measurement: cited"
  exit 0
fi
printf '%s\n' "$touched"
echo "::error::src/gpu or src/kernels changed without a measurement cited in the commit messages (before/after, bench, parity, witness)"
exit 1
