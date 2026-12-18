#!/usr/bin/env bash
# The libFuzzer campaign (veille.yml, fuzz job) runs all tests/fuzz targets: the functions of fuzz_targets.h
# are exactly those fuzz-targets.py extracts from CMakeLists.txt, and each one has its corpus. A target
# missing from the campaign was only fuzzed by ctest's short replay.
set -euo pipefail
cd "$(dirname "$0")/../.."
extracted="$(python3 -I tools/ci/fuzz-targets.py | sort)"
declared="$(sed -n 's/^int \([a-z_0-9]*\)(const std::uint8_t\* data.*/\1/p' tests/fuzz/fuzz_targets.h | sort)"
bad=0
if ! diff <(echo "$declared") <(echo "$extracted") >&2; then
  echo "check-fuzz-targets : '<' déclarée dans fuzz_targets.h, '>' extraite pour la campagne : elles doivent être les mêmes" >&2
  bad=1
fi
for name in $extracted; do
  [ -d "tests/fuzz/corpus/$name" ] || { echo "check-fuzz-targets : $name n'a pas de corpus" >&2; bad=1; }
done
echo "fuzz : $(echo "$extracted" | wc -l) cibles pour la campagne"
exit "$bad"
