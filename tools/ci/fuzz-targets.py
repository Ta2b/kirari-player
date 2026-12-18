#!/usr/bin/env python3
"""The libFuzzer targets declared in tests/fuzz/CMakeLists.txt, one per line.

The list spans several lines and is made of several `set(...)` calls: a line-by-line `sed` lost eleven of them.
veille.yml (fuzz job) uses it to build and run the campaign; check-fuzz-targets.sh checks that no target escapes
the campaign.
"""
import pathlib
import re
import sys

root = pathlib.Path(__file__).resolve().parents[2]
text = (root / "tests/fuzz/CMakeLists.txt").read_text(encoding="utf-8")
targets = []
for match in re.finditer(r"set\(kirari_fuzz_(?:parser_)?targets\b([^)]*)\)", text):
    targets += match.group(1).split()
if not targets or len(set(targets)) != len(targets):
    sys.exit("fuzz-targets : liste vide ou cible en double dans tests/fuzz/CMakeLists.txt")
print("\n".join(targets))
