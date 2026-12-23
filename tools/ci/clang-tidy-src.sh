#!/usr/bin/env bash
# clang-tidy on the src/ files the given configuration compiles (its compile_commands.json). The CUDA backend
# when its SDK is missing from this configuration and another system's sources cannot be analysed without
# their headers: they are named at the top of the output instead of failing on "file not found".
# KIRARI_TIDY_BASE (a git reference, "origin/main"): only analyses the src/ files changed since its merge base
# with HEAD, and those that include (even through another header) a changed header; all of src/ if
# .clang-tidy, cmake/, CMakePresets.json or the root CMakeLists.txt changes, or if the difference cannot be
# computed. Headers are followed by their #include "…", relative to src/ or to the includer's folder: a
# changed src/core header no longer sends all of src/ (13 min) to analysis. What an unusual macro or include
# path hides from this choice, only a ci.yml run on main sees: it leaves the variable empty and analyses
# everything. KIRARI_TIDY_ONLY (a regular expression on the path, "^src/gpu/nvidia/"): only those files. The
# CUDA job only analyses what the Linux job does not compile. KIRARI_TIDY_SHARD ("2/3"): only the 2nd share out
# of 3 of the selected files, to spread the analysis over several jobs (all of src/ took 20 min on a single one,
# run 46803487430). Usage: tools/ci/clang-tidy-src.sh <build folder> [clang-tidy executable]
set -euo pipefail

build=${1:?build folder expected}
tidy=${2:-clang-tidy-20}
root=$(git rev-parse --show-toplevel)
cd "$root"
[[ -f "$build/compile_commands.json" ]] || { echo "$build/compile_commands.json absent" >&2; exit 2; }

list=$(mktemp)
only=$(mktemp)
trap 'rm -f "$list" "$only"' EXIT
if [[ -n "${KIRARI_TIDY_BASE:-}" ]] && git diff --name-only --diff-filter=d "$KIRARI_TIDY_BASE...HEAD" > "$only" 2>/dev/null; then
  if grep -qE '^\.clang-tidy$|^CMakeLists\.txt$|^cmake/|^CMakePresets\.json$' "$only"; then
    echo "clang-tidy: rules or root CMake changed, all of src/"
    : > "$only"
  else
    git ls-files -z -- 'src/*.h' 'src/*.hpp' 'src/*.inc' 'src/*.cuh' 'src/*.cpp' \
      | python3 "$root/tools/ci/tidy-includers.py" "$root" "$only" > "$only.cpp"
    mv "$only.cpp" "$only"
    echo "clang-tidy: $(wc -l < "$only") files changed or including a header changed since $KIRARI_TIDY_BASE"
    [[ -s "$only" ]] || { echo "clang-tidy: nothing to analyse"; exit 0; }
  fi
else
  # The difference cannot be computed (shallow clone, missing reference): all of src/, and it is said.
  [[ -z "${KIRARI_TIDY_BASE:-}" ]] || echo "clang-tidy: ${KIRARI_TIDY_BASE}...HEAD not found (shallow clone?), all of src/" >&2
  : > "$only"
fi
git ls-files -z -- 'src/*.cpp' | python3 -c '
import json, os, sys
root, db_path, out, only_path = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
compiled = {os.path.relpath(os.path.join(e["directory"], e["file"]), root)
            for e in json.load(open(db_path))}
tracked = [f for f in sys.stdin.read().split("\0") if f]
only = {l.strip() for l in open(only_path) if l.strip()}
if only:
    tracked = [f for f in tracked if f in only]
import re
pattern = os.environ.get("KIRARI_TIDY_ONLY", "")
if pattern:
    tracked = [f for f in tracked if re.search(pattern, f)]
shard = os.environ.get("KIRARI_TIDY_SHARD", "")
if shard:
    index, count = (int(x) for x in shard.split("/"))
    tracked = [f for i, f in enumerate(sorted(tracked)) if i % count == index - 1]
skipped = [f for f in tracked if f not in compiled]
with open(out, "wb") as o:
    o.write(b"".join(f.encode() + b"\0" for f in tracked if f in compiled))
print(f"clang-tidy: {len(tracked) - len(skipped)} files, {len(skipped)} outside this configuration")
for f in skipped:
    print(f"  ignored: {f}")
' "$root" "$build/compile_commands.json" "$list" "$only"

# A Homebrew clang-tidy does not know Xcode's SDK: without it, <cstddef> is missing and each declaration is
# misread (functions taken for variables).
extra=()
if [[ "$(uname -s)" == Darwin ]]; then
  extra=(--extra-arg="-isysroot$(xcrun --show-sdk-path)")
fi
xargs -0 -r -n1 -P"$(getconf _NPROCESSORS_ONLN)" "$tidy" -p "$build" --quiet ${extra[@]+"${extra[@]}"} < "$list"
