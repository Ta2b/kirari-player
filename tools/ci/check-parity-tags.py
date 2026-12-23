#!/usr/bin/env python3
"""A CUDA case that compares a kernel with its reference carries [parity].

`ctest -L parity` is the gate cited for any change to src/gpu or src/kernels (CLAUDE.md): it only runs the
Catch2 cases tagged [parity] of the CUDA test executables. A case without the tag escapes it when
- its body computes a reference: a function of kernels::ref, lower's interpreter (lower::run) or a helper of its
  file that does (the conversions to and from FP16 prepare inputs, they are not a reference);
- its name says it compares ("against the reference", "follows", "to the bit", "exact").

A case that does either without being a kernel's parity goes into KNOWN with its reason.

    python3 -I tools/ci/check-parity-tags.py [repository-root]
"""
import re
import sys
from pathlib import Path

# The executables of the CUDA module, whose [parity] cases `ctest -L parity` runs.
FOLDERS = ("tests/unit/backend_cuda", "tests/unit/backend_span_fp16_kernels")
COMPARES = re.compile(r"\bagainst\b|\bfollows?\b|\bto the bit\b|\bexact\b|\bsame bytes\b|\bbits of\b", re.I)
REFERENCE = re.compile(r"\bref::(?!float_to_half\b|half_to_float\b)[a-z]\w*\s*\(|\blower::run\s*\(")
# Hidden groups judged by their own hardware test (kirari_add_hardware_tests), and benches.
HIDDEN_GROUPS = {"[.cross_parity]", "[.bench]", "[.cross_bench]"}
# name prefix → reason; kept short.
KNOWN = {
    "Cross bench:": "a timing bench, not a comparison",
}
CASE = re.compile(r'\bTEST_CASE\s*\(\s*((?:"(?:[^"\\]|\\.)*"\s*)+),\s*"([^"]*)"', re.S)
LITERAL = re.compile(r'"((?:[^"\\]|\\.)*)"')
COMMENT = re.compile(r"//[^\n]*")
# A definition at the start of a line, down to the brace that closes it at the start of another (clang-format).
DEFINITION = re.compile(r"^(?!namespace\b)[A-Za-z][^;{]*\{(?:\n.*?^\}|[^\n]*\}$)", re.S | re.M)
NAME = re.compile(r"\b(\w+)\s*\(")


def blocks(text):
    """(TEST_CASE match or None, function name, offset, body) of each definition of a file."""
    for match in DEFINITION.finditer(text):
        case = CASE.match(match.group(0))
        name = NAME.search(match.group(0))
        body = match.group(0)[case.end() if case else name.end() if name else 0 :]
        yield case, name.group(1) if name else "", match.start(), COMMENT.sub("", body)


def cases(root):
    """(place, name, tags, whether the body computes a reference) of each TEST_CASE."""
    for folder in FOLDERS:
        for path in sorted((root / folder).glob("*.cpp")):
            text = path.read_text(encoding="utf-8")
            found = list(blocks(text))
            # The helpers that compute a reference, then those that call them.
            helpers: set[str] = set()
            grown = True
            while grown:
                calls = re.compile(r"\b(?:%s)\s*\(" % "|".join(helpers)) if helpers else None
                now = {name for case, name, _, body in found
                       if case is None and name and (REFERENCE.search(body) or (calls and calls.search(body)))}
                grown = now != helpers
                helpers = now
            calls = re.compile(r"\b(?:%s)\s*\(" % "|".join(helpers)) if helpers else None
            for case, _, start, body in found:
                if case is None:
                    continue
                name = "".join(LITERAL.findall(case.group(1)))
                line = text.count("\n", 0, start) + 1
                computes = bool(REFERENCE.search(body) or (calls and calls.search(body)))
                yield f"{path.relative_to(root).as_posix()}:{line}", name, case.group(2), computes


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[2])
    bad = []
    seen = 0
    for where, name, tags, computes in cases(root):
        seen += 1
        if not (computes or COMPARES.search(name)) or "[parity]" in tags:
            continue
        if any(group in tags for group in HIDDEN_GROUPS) or any(name.startswith(k) for k in KNOWN):
            continue
        bad.append(f"{where}: \"{name}\" {tags}")
    written = sum(len(CASE.findall(path.read_text(encoding="utf-8")))
                  for folder in FOLDERS for path in (root / folder).glob("*.cpp"))
    if seen == 0 or seen != written:
        print(f"check-parity-tags: {seen} TEST_CASE read out of {written} under " + ", ".join(FOLDERS), file=sys.stderr)
        return 1
    if bad:
        print("compares a kernel with its reference without [parity] (ctest -L parity skips it):", file=sys.stderr)
        print("\n".join("  " + line for line in bad), file=sys.stderr)
        return 1
    print(f"check-parity-tags: {seen} CUDA cases read, every comparison tagged [parity]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
