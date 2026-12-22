#!/usr/bin/env bash
# Skipped tests no longer pass for successes: their number, read from ctest's JUnit report, does not exceed
# the job's known ceiling (tools/ci/skip-ceiling.txt). One more skip is a test that no longer runs: raising
# the ceiling is done on purpose, in the same commit, with the reason.
#   tools/ci/check-skips.sh build/linux-prefix/junit.xml lavapipe
set -euo pipefail
report="$1"
job="$2"
here="$(cd "$(dirname "$0")" && pwd)"
# A missing or empty report proves nothing: without this guard, grep wrote nothing and the script ended on
# "passed".
[ -s "$report" ] || { echo "check-skips: JUnit report missing or empty: $report" >&2; exit 1; }
floor_file="$here/tests-floor.txt"
ceiling="$(awk -v job="$job" '$1 == job { print $2 }' "$here/skip-ceiling.txt")"
if [ -z "$ceiling" ]; then
  echo "check-skips: no ceiling for job \"$job\" in skip-ceiling.txt" >&2
  exit 1
fi
skipped="$(grep -c '<skipped' "$report" || true)"
skipped="${skipped:-0}"  # one line per skipped case
echo "skipped tests: $skipped (ceiling $ceiling)"
grep -o '<testcase name="[^"]*"[^>]*status="notrun"' "$report" | sed 's/<testcase name="\([^"]*\)".*/  \1/' || true
if [ "$skipped" -gt "$ceiling" ]; then
  echo "check-skips: $skipped skipped tests, more than the ceiling $ceiling of \"$job\"" >&2
  exit 1
fi
# Floor: an empty or truncated report (a target that was not built, a filter too broad) must not pass for a
# success. The number of cases in the report does not go below the job's floor, tools/ci/tests-floor.txt.
total="$(grep -c '<testcase ' "$report" || true)"
total="${total:-0}"
minimum="$(awk -v job="$job" '$1 == job { print $2 }' "$floor_file" 2>/dev/null)"
if [ -z "$minimum" ]; then
  echo "check-skips: no floor for job \"$job\" in tests-floor.txt" >&2
  exit 1
fi
echo "tests run or skipped: $total (floor $minimum)"
if [ "$total" -lt "$minimum" ]; then
  echo "check-skips: only $total cases in the report, fewer than the floor $minimum of \"$job\"" >&2
  exit 1
fi
# A floor left far behind no longer sees a module's tests go: 95 % of this run's count is the one to write. A
# small job may already be there and yet under 90 % (6 of 7 cases).
suggested=$((total * 95 / 100))
if [ "$minimum" -lt "$suggested" ] && [ $((minimum * 100)) -lt $((total * 90)) ]; then
  echo "check-skips: the floor $minimum of \"$job\" is under 90 % of this run's $total cases: raise it to $suggested (tools/ci/tests-floor.txt)" >&2
  exit 1
fi
if [ "$minimum" -lt "$suggested" ]; then
  echo "::notice::floor of \"$job\" at $minimum; 95 % of this run's $total cases: $suggested (tools/ci/tests-floor.txt)"
fi
