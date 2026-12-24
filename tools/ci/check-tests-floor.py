#!/usr/bin/env python3
"""The floors of tools/ci/tests-floor.txt against the cases of the sources, in seconds and without a build.

check-skips.sh refuses a floor under 90 % of a run's count, but only at the end of a whole CI run, which then turns red
without a failed test. The same rule here, on the TEST_CASEs of tests/unit. This count is a little above
ctest's: it also holds the hidden cases and those of another system.
Jobs left out: windows (cases compiled elsewhere only) and core-tsan (seven cases)."""
import json
import os
import re
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
CASE = re.compile(r'^\s*(?:TEST_CASE|TEST_CASE_METHOD|TEMPLATE_TEST_CASE)\(\s*(?:\w+,\s*)?"((?:[^"\\]|\\.)*)"', re.M)
CUDA = ("backend_cuda", "backend_span_fp16_kernels")  # modules built on a CUDA machine only
CORE = ("core", "kernels")  # what KIRARI_BUILD_PLAYER=OFF builds
PLAYER_JOBS = ("lavapipe", "asan-ubsan", "tsan", "arch-player", "linux-release")
CORE_JOBS = ("core-gcc-13", "core-clang-20", "core-asan-ubsan", "arch")


def sources():
    """The text of each test source, with its module."""
    unit = os.path.join(ROOT, "tests", "unit")
    for folder, _, files in sorted(os.walk(unit)):
        module = os.path.relpath(folder, unit).split(os.sep)[0]
        if module in CUDA:
            continue
        for name in sorted(files):
            if name.endswith((".cpp", ".h")):
                with open(os.path.join(folder, name), encoding="utf-8") as f:
                    yield module, f.read()


def preset_filter(preset):
    with open(os.path.join(ROOT, "CMakePresets.json"), encoding="utf-8") as f:
        presets = json.load(f)["testPresets"]
    return re.compile(next(p for p in presets if p["name"] == preset)["filter"]["include"]["name"])


def main():
    floors = {}
    with open(os.path.join(ROOT, "tools", "ci", "tests-floor.txt"), encoding="utf-8") as f:
        for line in f:
            if line.strip() and not line.startswith("#"):
                job, floor = line.split()
                floors[job] = int(floor)
    texts = list(sources())
    names = [f"{module}: {case}" for module, text in texts for case in CASE.findall(text)]  # as ctest names them
    core = sum(n.split(":")[0] in CORE for n in names)
    pr = preset_filter("linux-prefix-tsan-pr")
    counts = {job: len(names) for job in PLAYER_JOBS} | {job: core for job in CORE_JOBS}
    # One replay per corpus (check-fuzz-targets.sh), and the unit cases with the same label.
    counts["asan-fuzz"] = (len(os.listdir(os.path.join(ROOT, "tests", "fuzz", "corpus")))
                           + sum(text.count("[fuzz]") for _, text in texts))
    counts["tsan-pr"] = sum(pr.search(n) is not None for n in names)
    bad = 0
    for job, count in counts.items():
        floor = floors.get(job, 0)
        if floor * 100 < count * 90 or floor > count:
            print(f"check-tests-floor: {job}: floor {floor} for {count} cases in the sources: count again "
                  f"(ctest --show-only) and write 95 % of it in tools/ci/tests-floor.txt", file=sys.stderr)
            bad = 1
    if not bad:
        print(f"floors: {len(names)} cases for the player, {counts['tsan-pr']} for tsan-pr, "
              f"{core} for the core, {counts['asan-fuzz']} for asan-fuzz")
    return bad


if __name__ == "__main__":
    sys.exit(main())
