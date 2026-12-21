#!/usr/bin/env python3
"""A CUDA case that compares a kernel with its reference carries [parity].

`ctest -L parity` is the gate cited for any change to src/gpu or src/kernels (CLAUDE.md): it only runs the
Catch2 cases tagged [parity] of the CUDA test executables. A case whose name says it compares a kernel's output
with a reference ("against the reference", "follows", "to the bit", "exact") without the tag escapes it.

A case that compares without being a kernel's parity goes into KNOWN with its reason.

    python3 -I tools/ci/check-parity-tags.py [repository-root]
"""
import re
import sys
from pathlib import Path

# The executables of the CUDA module, whose [parity] cases `ctest -L parity` runs.
FOLDERS = ("tests/unit/backend_cuda", "tests/unit/backend_span_fp16_kernels")
COMPARES = re.compile(r"\bagainst\b|\bfollows?\b|\bto the bit\b|\bexact\b|\bsame bytes\b|\bbits of\b", re.I)
# Hidden groups judged by their own hardware test (kirari_add_hardware_tests), and benches.
HIDDEN_GROUPS = {"[.cross_parity]", "[.bench]", "[.cross_bench]"}
# name prefix → reason; kept short.
KNOWN = {
    "Cross bench:": "a timing bench, not a comparison",
}
CASE = re.compile(r'\bTEST_CASE\s*\(\s*((?:"(?:[^"\\]|\\.)*"\s*)+),\s*"([^"]*)"', re.S)
LITERAL = re.compile(r'"((?:[^"\\]|\\.)*)"')


def cases(root):
    for folder in FOLDERS:
        for path in sorted((root / folder).glob("*.cpp")):
            text = path.read_text(encoding="utf-8")
            for match in CASE.finditer(text):
                name = "".join(LITERAL.findall(match.group(1)))
                line = text.count("\n", 0, match.start()) + 1
                yield f"{path.relative_to(root).as_posix()}:{line}", name, match.group(2)


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[2])
    bad = []
    seen = 0
    for where, name, tags in cases(root):
        seen += 1
        if not COMPARES.search(name) or "[parity]" in tags:
            continue
        if any(group in tags for group in HIDDEN_GROUPS) or any(name.startswith(k) for k in KNOWN):
            continue
        bad.append(f"{where}: \"{name}\" {tags}")
    if seen == 0:
        print("check-parity-tags: no TEST_CASE read under " + ", ".join(FOLDERS), file=sys.stderr)
        return 1
    if bad:
        print("compares a kernel with its reference without [parity] (ctest -L parity skips it):", file=sys.stderr)
        print("\n".join("  " + line for line in bad), file=sys.stderr)
        return 1
    print(f"check-parity-tags: {seen} CUDA cases read, every comparison tagged [parity]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
