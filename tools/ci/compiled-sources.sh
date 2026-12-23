#!/usr/bin/env bash
# The .cpp files of a folder (src or tests) to give to a clang check, separated by null bytes: those the given
# configuration compiles (its compile_commands.json). The others (the CUDA backend when its SDK is missing from
# this configuration, another system's sources) cannot be analysed without their headers: they are named on the
# error output, with the count, instead of failing on "file not found". Shared by clang-tidy-src.sh and
# check-shadow.sh, so that both look at the same changes.
# KIRARI_TIDY_BASE (a git reference, "origin/main"): only the files changed since its merge base with HEAD, and
# those that include (even through another header) a changed header; the whole folder if .clang-tidy, cmake/,
# CMakePresets.json or the root CMakeLists.txt changes, or if the difference cannot be computed. Headers are
# followed by their #include "…" (tidy-includers.py): a changed src/core header no longer sends all of src/
# (13 min) to analysis. What an unusual macro or include path hides from this choice, only a ci.yml run on main
# sees: it leaves the variable empty and analyses everything. KIRARI_TIDY_ONLY (a regular expression on the path,
# "^src/gpu/nvidia/"): only those files. The CUDA job only analyses what the Linux job does not compile.
# KIRARI_TIDY_SHARD ("2/3"): only the 2nd share out of 3 of the selected files, to spread the analysis over
# several jobs (all of src/ took 20 min on a single one, run 46803487430).
# Usage: tools/ci/compiled-sources.sh <build folder> <src|tests>
set -euo pipefail

build=${1:?build folder expected}
folder=${2:?src or tests expected}
root=$(git rev-parse --show-toplevel)
cd "$root"
[[ -f "$build/compile_commands.json" ]] || { echo "$build/compile_commands.json absent" >&2; exit 2; }

only=$(mktemp)
trap 'rm -f "$only" "$only.cpp"' EXIT
if [[ -n "${KIRARI_TIDY_BASE:-}" ]] && git diff --name-only --diff-filter=d "$KIRARI_TIDY_BASE...HEAD" > "$only" 2>/dev/null; then
  if grep -qE '^\.clang-tidy$|^CMakeLists\.txt$|^cmake/|^CMakePresets\.json$' "$only"; then
    echo "rules or root CMake changed, all of $folder/" >&2
    : > "$only"
  else
    git ls-files -z -- '*.h' '*.hpp' '*.inc' '*.cuh' '*.cpp' ':!third_party' \
      | python3 "$root/tools/ci/tidy-includers.py" "$root" "$only" "$folder" > "$only.cpp"
    mv "$only.cpp" "$only"
    echo "$folder/: $(wc -l < "$only") files changed or including a header changed since $KIRARI_TIDY_BASE" >&2
    [[ -s "$only" ]] || exit 0
  fi
else
  # The difference cannot be computed (shallow clone, missing reference): the whole folder, and it is said.
  [[ -z "${KIRARI_TIDY_BASE:-}" ]] || echo "${KIRARI_TIDY_BASE}...HEAD not found (shallow clone?), all of $folder/" >&2
  : > "$only"
fi
git ls-files -z -- "$folder/*.cpp" | python3 -c '
import json, os, re, sys
root, db_path, folder, only_path = sys.argv[1:5]
compiled = {os.path.relpath(os.path.join(e["directory"], e["file"]), root)
            for e in json.load(open(db_path))}
tracked = [f for f in sys.stdin.read().split("\0") if f]
only = {l.strip() for l in open(only_path) if l.strip()}
if only:
    tracked = [f for f in tracked if f in only]
pattern = os.environ.get("KIRARI_TIDY_ONLY", "")
if pattern:
    tracked = [f for f in tracked if re.search(pattern, f)]
shard = os.environ.get("KIRARI_TIDY_SHARD", "")
if shard:
    index, count = (int(x) for x in shard.split("/"))
    tracked = [f for i, f in enumerate(sorted(tracked)) if i % count == index - 1]
skipped = [f for f in tracked if f not in compiled]
sys.stdout.write("".join(f + "\0" for f in tracked if f in compiled))
print(f"{folder}/: {len(tracked) - len(skipped)} files, {len(skipped)} outside this configuration", file=sys.stderr)
for f in skipped:
    print(f"  ignored: {f}", file=sys.stderr)
' "$root" "$build/compile_commands.json" "$folder" "$only"
