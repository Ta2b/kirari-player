#!/usr/bin/env python3
"""A hidden Catch2 test (tag "[.name]") only runs if someone asks for it by name.

For each tests/unit/<module> folder, each hidden tag of its TEST_CASEs must be:
- registered by its CMakeLists.txt (kirari_add_hardware_tests, add_test with the "[name]" filter, or
  catch_discover_tests with TEST_SPEC "[name]");
- or run by a workflow of .github/workflows on this folder's binary;
- or named in MANUAL, with the reason why it stays manual.
Conversely, a registered group without any TEST_CASE carrying it is refused: Catch2 then runs nothing and the test
fails (or counts as skipped) without saying anything of what is missing.
Without a build: the sources, the CMakeLists.txt files and the workflows are read as they are.
"""
import glob
import os
import re
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

# The cases hidden on purpose: benches that print times, measurements without a threshold.
MANUAL = {
    ("backend_cuda", "bench"): "CUDA backend bench, times to read",
    ("backend_cuda", "cross_bench"): "cross bench, Vulkan against CUDA at the same load, times to read",
    ("vk_backend", "conv_writes_bench"): "convolution writes bench, times to read",
    ("vk_backend", "transposed_bench"): "transposed convolution bench, times to read",
    ("vk_backend", "wino_tiles_bench"): "Winograd tiles bench, times to read",
    ("vk_backend", "coopmat_grids_bench"): "coopmat on small grids bench, times to read",
    ("vk_backend", "drba_fused_bench"): "fused DistilDRBA bench, times to read",
    ("vk_backend", "ring_warp_bench"): "warp to 4K in the ring bench, times to read",
    ("vk_backend", "stages_bench"): "stages around the networks bench, times to read",
    ("vk_backend", "queues_bench"): "compute queues bench, the same network on each queue, times to read",
    ("vk_backend", "span_waves_bench"): "SPAN in each number of waves bench, times to read",
    ("vk_backend", "tfix_fused_bench"): "fused TemporalFix bench, times and profile to read",
    ("vk_backend", "artcnn_forms"): "ArtCNN bench, each kernel without matrix units at each cut, times to read",
    ("vk_backend", "artcnn_bench"): "ArtCNN bench, its kernel against the graph, times to read",
    ("vk_backend", "drba_heads_bench"): "DistilDRBA block heads bench, times to read",
    ("vk_backend", "gmfss_pair_bench"): "GMFSS pair bench, in pieces, times to read",
    ("vk_backend", "gmfss_pair_bench_whole"): "GMFSS pair bench, the whole graph, times to read",
    ("vk_backend", "gmfss_fusion_bench"): "GMFSS created-image bench, in pieces, times to read",
    ("vk_backend", "gmfss_fusion_bench_whole"): "GMFSS created-image bench, the whole graph, times to read",
    ("vk_backend", "window_bench"): "matrix kernels of GridNet's layers bench, times to read",
    ("vk_backend", "gmfss_flow_bench"): "GMFlow bench, a time per submission to read",
    ("vk_backend", "gmfss_flow_repeat"): "GMFlow launched twenty times, its bits counted on the machine's card",
    ("vk_backend", "rife_fused_bench"): "fused RIFE bench, times to read",
    ("vk_backend", "rife_fused_bench_sizes"): "fused RIFE bench outside the table sizes, times to read",
    ("vk_backend", "isa_audit"): "machine code audit under Mesa's drm-shim, statistics to read",
    ("vk_backend", "isa_audit_candidates"): "machine code audit of each candidate, statistics to read",
    ("vk_backend", "table_capture"): "collection of a preset table on the machine's card, a cache to read back",
    ("render", "measure"): "grade measurements to read in nits, without a threshold",
}

CASE = re.compile(r"\b(?:TEST_CASE|TEST_CASE_METHOD|TEMPLATE_TEST_CASE|SCENARIO)\s*\((.*?)\)\s*\{", re.S)
TAG = re.compile(r"\[(\.?)([A-Za-z0-9_]+)\]")
HARDWARE = re.compile(r"kirari_add_hardware_tests\s*\(([^)]*)\)", re.S)
ADD_TEST = re.compile(r"add_test\s*\(.*?COMMAND\s+\S+\s+\"(\[[^\"]+\])\"", re.S)
DISCOVER = re.compile(r"catch_discover_tests\s*\([^)]*?TEST_SPEC\s+\"(\[[^\"]+\])\"", re.S)
WORKFLOW_RUN = re.compile(r"tests/unit/(\w+)/kirari_\w+(?:\.exe)?\"?\s+\"([^\"]+)\"")


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def strip_cmake_comments(text):
    return "\n".join(line.split("#", 1)[0] for line in text.splitlines())


def tags_of(module_dir):
    """The tags of the folder's TEST_CASEs: ({name: hidden?}, [(case, tags) of the cases hidden by a lone "[.]"])."""
    tags = {}
    dotted = []
    for path in sorted(glob.glob(os.path.join(module_dir, "**", "*.cpp"), recursive=True)):
        for case in CASE.finditer(read(path)):
            for hidden, name in TAG.findall(case.group(1)):
                tags[name] = tags.get(name, False) or hidden == "."
            # "[.][group]": the case is hidden, and runs when any of its tags is asked for.
            if "[.]" in case.group(1):
                title = re.match(r'\s*"([^"]*)"', case.group(1))
                dotted.append((title.group(1) if title else "?", {name for _, name in TAG.findall(case.group(1))}))
    return tags, dotted


def registered_in(cmake_path):
    if not os.path.isfile(cmake_path):
        return set()
    text = strip_cmake_comments(read(cmake_path))
    names = set()
    for call in HARDWARE.finditer(text):
        names.update(call.group(1).split()[3:])  # target, label, timeout, then the groups
    for spec in ADD_TEST.findall(text) + DISCOVER.findall(text):
        names.update(name for _, name in TAG.findall(spec))
    return names


def run_by_workflows():
    runs = {}
    for path in glob.glob(os.path.join(ROOT, ".github", "workflows", "*.yml")):
        # A command continued on the next line ("kirari_vk_backend_tests \\", then the spec) is one command.
        for module, spec in WORKFLOW_RUN.findall(re.sub(r"\\\n\s*", " ", read(path))):
            runs.setdefault(module, set()).update(name for _, name in TAG.findall(spec))
    return runs


def main():
    errors = []
    workflows = run_by_workflows()
    seen_manual = set()
    for module_dir in sorted(glob.glob(os.path.join(ROOT, "tests", "unit", "*", ""))):
        module = os.path.basename(os.path.dirname(module_dir))
        tags, dotted = tags_of(module_dir)
        cmake = os.path.join(module_dir, "CMakeLists.txt")
        registered = registered_in(cmake)
        launched = registered | workflows.get(module, set())
        for name, hidden in sorted(tags.items()):
            if not hidden:
                continue
            if (module, name) in MANUAL:
                seen_manual.add((module, name))
                continue
            if name not in launched:
                errors.append(f"tests/unit/{module}: [.{name}] is registered nowhere "
                              f"(kirari_add_hardware_tests, or MANUAL of {os.path.basename(__file__)})")
        for title, names in dotted:
            seen_manual.update((module, name) for name in names if (module, name) in MANUAL)
            if not names & launched and not any((module, name) in MANUAL for name in names):
                errors.append(f"tests/unit/{module}: \"{title}\" is hidden by [.] and none of its tags is registered "
                              f"(kirari_add_hardware_tests, or MANUAL of {os.path.basename(__file__)})")
        for name in sorted(registered - set(tags)):
            errors.append(f"tests/unit/{module}/CMakeLists.txt: group \"{name}\" has no TEST_CASE")
    for module, name in sorted(set(MANUAL) - seen_manual):
        if not os.path.isdir(os.path.join(ROOT, "tests", "unit", module)):
            continue  # the whole module is gone (or a trial repository of test-ci-scripts.sh)
        errors.append(f"MANUAL: [.{name}] no longer exists in tests/unit/{module}, remove the entry")
    for error in errors:
        print(f"::error::{error}", file=sys.stderr)
    if errors:
        return 1
    print("hidden tests: each registered, run by a workflow or kept manual for its reason")
    return 0


if __name__ == "__main__":
    sys.exit(main())
