#!/usr/bin/env python3
"""The .cpp files of a folder to analyse for a list of changed files (compiled-sources.sh).

Standard input: the tracked files (headers and .cpp), separated by null bytes. Arguments: the repository root, the
file that lists the changed paths, one per line, and the folder of the .cpp files wanted, src or tests. Output: one
.cpp per line, those that changed and those that include a changed header, directly or through other headers. An
#include "…" is read relative to src/ ("core/log.h") or to the includer's folder ("kirari_vk_backend_spirv.h");
in tests/, whose CMakeLists.txt add folders to the include path, a name found at neither is any header of tests/
that ends with it.
"""
import os
import re
import sys

INCLUDE = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.MULTILINE)
HEADER_EXT = (".h", ".hpp", ".inc", ".cuh")


def main() -> int:
    root, changed_path, folder = sys.argv[1:4]
    tracked = [f for f in sys.stdin.read().split("\0") if f]
    with open(changed_path, encoding="utf-8") as f:
        changed = {line.strip() for line in f if line.strip()}

    # Who includes what: for each file, the tracked files it includes.
    known = set(tracked)
    test_headers = [f for f in tracked if f.startswith("tests/") and f.endswith(HEADER_EXT)]
    includers: dict[str, set[str]] = {}
    for path in tracked:
        try:
            with open(os.path.join(root, path), encoding="utf-8", errors="replace") as f:
                text = f.read()
        except OSError:
            continue
        here = os.path.dirname(path)
        for name in INCLUDE.findall(text):
            for candidate in (os.path.normpath(os.path.join("src", name)), os.path.normpath(os.path.join(here, name))):
                if candidate in known:
                    includers.setdefault(candidate, set()).add(path)
                    break
            else:
                if path.startswith("tests/"):
                    for header in test_headers:
                        if header.endswith("/" + name):
                            includers.setdefault(header, set()).add(path)

    # The changed headers, then everything that includes them, step by step.
    reached = {f for f in changed if f in known}
    todo = [f for f in reached if f.endswith(HEADER_EXT)]
    while todo:
        header = todo.pop()
        for user in includers.get(header, ()):
            if user not in reached:
                reached.add(user)
                if user.endswith(HEADER_EXT):
                    todo.append(user)

    for path in sorted(reached):
        if path.startswith(folder + "/") and path.endswith(".cpp"):
            print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
