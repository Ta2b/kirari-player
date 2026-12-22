#!/usr/bin/env python3
"""Complexity of the functions of src/: under CCN 25 and 120 lines, measured by lizard.

The functions that already exceed them are listed in complexity-baseline.txt with their measurement: they can only
go down. A new function beyond the bounds, or a listed function that grows, is refused. A function that shrinks
lowers its entry in the same change, and leaves the list once below the bounds (--update rewrites it): an entry
above its measurement let the function grow back to its old size unseen. This is the bound CI applies; clang-tidy's
cognitive complexity and function size (.clang-tidy) are a looser net with their own NOLINT markers.
"""
import csv
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
BASELINE = os.path.join(os.path.dirname(__file__), "complexity-baseline.txt")
MAX_CCN, MAX_LENGTH = 25, 120


def lizard_rows(root, targets):
    out = subprocess.run([sys.executable, "-m", "lizard", "--csv", "-l", "cpp", *targets], cwd=root, check=True,
                         capture_output=True, text=True).stdout
    for line in out.splitlines():
        # NLOC, CCN, token, PARAM, length, location, file, function, long_name, start, end
        cells = next(iter(csv.reader([line])))
        if len(cells) >= 9:
            yield int(cells[1]), int(cells[4]), cells[6], cells[7]


def cuda_rows():
    """The .cu and .cuh files of src/ (the CUDA backend), which lizard does not read under their extension: copied
    as .cpp into a temporary folder that keeps the paths, measured, then renamed as originally."""
    files = subprocess.run(["git", "ls-files", "-z", "--", "src/*.cu", "src/*.cuh"], cwd=ROOT, check=True,
                           capture_output=True, text=True).stdout.split("\0")
    files = [f for f in files if f]
    if not files:
        return
    with tempfile.TemporaryDirectory() as tmp:
        for f in files:
            dest = os.path.join(tmp, f + ".cpp")
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            shutil.copyfile(os.path.join(ROOT, f), dest)
        for ccn, length, path, name in lizard_rows(tmp, ["src"]):
            yield ccn, length, path.removesuffix(".cpp"), name


def measure():
    found = {}
    for ccn, length, path, name in [*lizard_rows(ROOT, ["src"]), *cuda_rows()]:
        if ccn > MAX_CCN or length > MAX_LENGTH:
            key = f"{os.path.relpath(path, ROOT) if os.path.isabs(path) else path}\t{name}"
            prev = found.get(key)
            found[key] = (max(ccn, prev[0]), max(length, prev[1])) if prev else (ccn, length)
    return found


def main():
    found = measure()
    if "--update" in sys.argv:
        with open(BASELINE, "w", encoding="utf-8") as f:
            f.write("# file\tfunction\tCCN\tlines: functions beyond CCN 25 or 120 lines, which can only go down "
                    "(check-complexity.py)\n")
            for key in sorted(found):
                f.write(f"{key}\t{found[key][0]}\t{found[key][1]}\n")
        print(f"complexity: {len(found)} functions beyond the bounds, list rewritten")
        return 0
    known = {}
    for line in open(BASELINE, encoding="utf-8"):
        if line.startswith("#") or not line.strip():
            continue
        path, name, ccn, length = line.rstrip("\n").split("\t")
        known[f"{path}\t{name}"] = (int(ccn), int(length))
    errors = []
    for key, (ccn, length) in sorted(found.items()):
        path, name = key.split("\t")
        if key not in known:
            errors.append(f"{path}: {name}: CCN {ccn}, {length} lines (at most {MAX_CCN} and {MAX_LENGTH})")
        elif ccn > known[key][0] or length > known[key][1]:
            errors.append(f"{path}: {name} grows: CCN {known[key][0]} → {ccn}, {known[key][1]} → {length} lines")
        elif (ccn, length) != known[key]:
            errors.append(f"{path}: {name} shrank: CCN {known[key][0]} → {ccn}, {known[key][1]} → {length} lines: "
                          "lower its entry (--update)")
    for key in sorted(k for k in known if k not in found):
        path, name = key.split("\t")
        errors.append(f"{path}: {name} is now under the bounds (or gone): remove its entry (--update)")
    for line in errors:
        print(line)
    if errors:
        print("::error::complexity: split the function, or lower the entries left too high "
              "(tools/ci/check-complexity.py)")
        return 1
    print(f"complexity: {len(found)} functions beyond the bounds, none new, each at its listed measurement")
    return 0


if __name__ == "__main__":
    sys.exit(main())
