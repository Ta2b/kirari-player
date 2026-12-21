#!/usr/bin/env python3
"""Report of the hardware tests of an NVIDIA machine: what the CI cannot judge without a card.

No CI job runs the CUDA kernels or NVDEC: a regression there passes a green CI. Before a final tag, the tests
that need the card (`ctest -L nvidia|gpu|models|cuda`) run on the reference machine, and this script writes
their report, which release-guard.yml checks (`check`: same commit, an RTX card, a clean tree, no failure,
every test of tools/release/hardware-required.txt passed with none of its Catch cases skipped, skips under the
ceiling of tools/release/hardware-skip-ceiling.txt, the parity margins attached).

  Linux    : ctest --preset linux-prefix-cuda-hardware --output-junit hw.xml
  Windows  : ctest --preset windows-rtx --output-junit hw.xml   (every test: rendering and the fallback Vulkan too)
  then     : python3 tools/release/hardware_report.py write --platform linux|windows --junit hw.xml \
               --cases <build>/hardware-cases \
               --parity <build>/tests/unit/backend_cuda/parite.tsv \
               --parity <build>/tests/unit/backend_span_fp16_kernels/parite.tsv \
               --out hardware-report-<platform>.json
             gh release upload v<VERSION> hardware-report-linux.json hardware-report-windows.json
  check    : python3 tools/release/hardware_report.py check --sha <commit> --platform linux hardware-report-linux.json
"""
import argparse
import json
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CEILINGS = ROOT / "tools/release/hardware-skip-ceiling.txt"
REQUIRED = ROOT / "tools/release/hardware-required.txt"


def run(*command):
    try:
        return subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def read_junit(path):
    """(total, failures, names of the skipped, names of the passed) of a ctest JUnit report."""
    total = failed = 0
    skipped = []
    passed = []
    for case in ET.parse(path).getroot().iter("testcase"):
        total += 1
        name = case.get("name", "?")
        if case.find("failure") is not None or case.find("error") is not None or case.get("status") == "fail":
            failed += 1
        elif case.find("skipped") is not None or case.get("status") in ("notrun", "disabled"):
            skipped.append(name)
        else:
            passed.append(name)
    return total, failed, skipped, passed


def case_file(name):
    """The Catch JUnit report of a hardware ctest test: tests/CMakeLists.txt names it by MAKE_C_IDENTIFIER."""
    stem = re.sub(r"[^A-Za-z0-9_]", "_", name)
    return "_" + stem if stem[:1].isdigit() else stem


def read_cases(folder):
    """Per hardware ctest test, its Catch cases: Catch returns 0 when only some cases skip, so ctest's report
    shows the group as passed. {file stem: {"passed": n, "failed": n, "skipped": [case names]}}."""
    groups = {}
    for path in sorted(Path(folder).glob("*.xml")):
        passed = failed = 0
        skipped = []
        try:
            root = ET.parse(path).getroot()
        except (OSError, ET.ParseError) as error:
            sys.exit(f"hardware_report: {path}: {error}")
        for case in root.iter("testcase"):
            if case.find("failure") is not None or case.find("error") is not None:
                failed += 1
            elif case.find("skipped") is not None:
                skipped.append(case.get("name", "?"))
            else:
                passed += 1
        groups[path.stem] = {"passed": passed, "failed": failed, "skipped": skipped}
    if not groups:
        sys.exit(f"hardware_report: no Catch case report in {folder} (configure with KIRARI_HARDWARE_TESTS=ON)")
    return groups


def read_parity(paths):
    """The margin lines of the parite.tsv reports (node_parity.h, cross_parity.cpp) of this run."""
    rows = []
    for path in paths:
        try:
            rows += [line for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
        except OSError as error:
            sys.exit(f"hardware_report: {path}: {error}")
    return rows


def write(args):
    total, failed, skipped, passed = read_junit(args.junit)
    gpu = run("nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader")
    report = {
        "platform": args.platform,
        "commit": run("git", "rev-parse", "HEAD"),
        # Untracked files too: a .cu created and not added is compiled into the tested build.
        "dirty": bool(run("git", "status", "--porcelain", "--untracked-files=normal")),
        "gpu": gpu.splitlines()[0] if gpu else "",
        "total": total,
        "failed": failed,
        "skipped": len(skipped),
        "skipped_names": skipped,
        "passed_names": passed,
        "cases": read_cases(args.cases),
        "parity": read_parity(args.parity),
    }
    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{args.out}: {total} cases, {failed} failures, {len(skipped)} skipped, {len(report['parity'])} parity"
          f" margins, card \"{report['gpu'] or 'unknown'}\"")
    return 0


def ceiling(platform):
    for line in CEILINGS.read_text(encoding="utf-8").splitlines():
        match = re.match(rf"^{platform}\s+(\d+)\s*(#.*)?$", line)
        if match:
            return int(match.group(1))
    sys.exit(f"hardware_report: no ceiling for \"{platform}\" in {CEILINGS}")


def required(platform):
    """The tests that must have passed: a skipped kernel test judged nothing, whatever the skip count."""
    names = []
    for line in REQUIRED.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^(all|linux|windows)\s+(.+?)\s*$", line)
        if match and match.group(1) in ("all", platform):
            names.append(match.group(2))
    if not names:
        sys.exit(f"hardware_report: no required test for \"{platform}\" in {REQUIRED}")
    return names


def check(args):
    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    problems = []
    if report.get("platform") != args.platform:
        problems.append(f"report from another platform ({report.get('platform')})")
    if report.get("commit") != args.sha:
        problems.append(f"report from commit {report.get('commit')}, not {args.sha}")
    if report.get("dirty"):
        problems.append("tree modified at launch time")
    if not report.get("gpu"):
        problems.append("no NVIDIA card recorded (nvidia-smi)")
    elif "RTX" not in report["gpu"]:
        problems.append(f"card \"{report['gpu']}\" is not an RTX: the CUDA backend only runs on RTX")
    if report.get("total", 0) < 1:
        problems.append("no test run")
    if report.get("failed", 1) != 0:
        problems.append(f"{report.get('failed')} tests failed")
    passed = set(report.get("passed_names", []))
    missing = [name for name in required(args.platform) if name not in passed]
    if missing:
        problems.append("required tests not passed (skipped or absent): " + ", ".join(missing))
    cases = report.get("cases")
    if cases is None:
        # Reports written before the case reports existed (the waivers of past prereleases refer to them).
        print(f"hardware_report: {args.platform}: warning: no Catch case report, partial skips not checked",
              file=sys.stderr)
    else:
        for name in required(args.platform):
            if name in missing:
                continue
            group = cases.get(case_file(name))
            if group is None:
                problems.append(f"{name}: no Catch case report (write --cases <build>/hardware-cases)")
            elif group.get("skipped") or group.get("failed") or group.get("passed", 0) < 1:
                problems.append(f"{name}: {group.get('passed', 0)} cases passed, {group.get('failed', 0)} failed,"
                                f" skipped: " + (", ".join(group.get("skipped", [])) or "none"))
    if not report.get("parity"):
        problems.append("no parity margin attached (write --parity <build>/tests/unit/.../parite.tsv)")
    limit = ceiling(args.platform)
    if report.get("skipped", 10**9) > limit:
        problems.append(f"{report.get('skipped')} tests skipped, more than the ceiling {limit}: "
                        + ", ".join(report.get("skipped_names", [])))
    for problem in problems:
        print(f"hardware_report: {args.platform}: {problem}", file=sys.stderr)
    if not problems:
        print(f"{args.platform}: {report['total']} cases on \"{report['gpu']}\", {report['skipped']} skipped (ceiling {limit})")
    return 1 if problems else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    w = sub.add_parser("write")
    w.add_argument("--platform", required=True, choices=["linux", "windows"])
    w.add_argument("--junit", required=True)
    w.add_argument("--out", required=True)
    w.add_argument("--cases", required=True, help="the build's hardware-cases folder (Catch reports per test)")
    w.add_argument("--parity", action="append", default=[], help="a parite.tsv report of this run (repeatable)")
    w.set_defaults(run=write)
    c = sub.add_parser("check")
    c.add_argument("--sha", required=True)
    c.add_argument("--platform", required=True, choices=["linux", "windows"])
    c.add_argument("report")
    c.set_defaults(run=check)
    args = parser.parse_args()
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
