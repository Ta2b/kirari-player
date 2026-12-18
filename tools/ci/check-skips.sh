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
[ -s "$report" ] || { echo "check-skips : rapport JUnit absent ou vide : $report" >&2; exit 1; }
floor_file="$here/tests-floor.txt"
ceiling="$(awk -v job="$job" '$1 == job { print $2 }' "$here/skip-ceiling.txt")"
if [ -z "$ceiling" ]; then
  echo "check-skips : aucun plafond pour la tâche « $job » dans skip-ceiling.txt" >&2
  exit 1
fi
skipped="$(grep -c '<skipped' "$report" || true)"
skipped="${skipped:-0}"  # one line per skipped case
echo "tests sautés : $skipped (plafond $ceiling)"
grep -o '<testcase name="[^"]*"[^>]*status="notrun"' "$report" | sed 's/<testcase name="\([^"]*\)".*/  \1/' || true
if [ "$skipped" -gt "$ceiling" ]; then
  echo "check-skips : $skipped tests sautés, plus que le plafond $ceiling de « $job »" >&2
  exit 1
fi
# Floor: an empty or truncated report (a target that was not built, a filter too broad) must not pass for a
# success. The number of cases in the report does not go below the job's floor, tools/ci/tests-floor.txt.
total="$(grep -c '<testcase ' "$report" || true)"
total="${total:-0}"
minimum="$(awk -v job="$job" '$1 == job { print $2 }' "$floor_file" 2>/dev/null)"
if [ -z "$minimum" ]; then
  echo "check-skips : aucun plancher pour la tâche « $job » dans tests-floor.txt" >&2
  exit 1
fi
echo "tests joués ou sautés : $total (plancher $minimum)"
# This run's count, to tighten the floor to 95 % of the actual number (tests-floor.txt) without digging
# through the reports.
suggested=$((total * 95 / 100))
if [ "$minimum" -lt "$suggested" ]; then
  echo "::notice::plancher de « $job » à $minimum ; 95 % des $total cas de ce lancement : $suggested (tools/ci/tests-floor.txt)"
fi
if [ "$total" -lt "$minimum" ]; then
  echo "check-skips : $total cas seulement dans le rapport, moins que le plancher $minimum de « $job »" >&2
  exit 1
fi
