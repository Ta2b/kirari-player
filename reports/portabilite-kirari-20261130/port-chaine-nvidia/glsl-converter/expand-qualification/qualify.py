#!/usr/bin/env python3
"""Construit et qualifie la copie Vulkan Expand sans charger de modèle."""

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys

HERE = Path(__file__).resolve().parent
CONVERTER = HERE.parent
ROOT = HERE.parents[4]
BASE = CONVERTER.parent / "span/mlir-parity/probe.cpp"
BUILD = HERE / "build"
EXE = BUILD / "probe"
SHADERS = (BUILD / "expand-16.spv", BUILD / "expand-32.spv")
sys.path.insert(0, str(CONVERTER))
from expand_recipe import plan_expand

CASES = (
    ("/Expand", (1, 6, 1, 1, 1), (1, 1, 1, 540, 960), (1, 6, 1, 540, 960),
     (0, 1, 0, 0, 0), (24300, 1, 1)),
    ("/aligner/Expand_3", (1, 1, 3, 68, 120), (1, 6, 1, 1, 1), (1, 6, 3, 68, 120),
     (0, 0, 8160, 120, 1), (1148, 1, 1)),
    ("odd_broadcast", (3, 1, 17), (5, 1, 3, 7, 17), (5, 1, 3, 7, 17),
     (0, 0, 17, 0, 1), (14, 1, 1)),
    ("target_singletons", (2, 3), (1, 1), (2, 3), (0, 0, 0, 3, 1), (1, 1, 1)),
    ("scalar", (), (129,), (129,), (0, 0, 0, 0, 0), (2, 1, 1)),
    ("dispatch_2d", (4097, 1), (4097, 2048), (4097, 2048), (0, 0, 0, 1, 0),
     (65535, 2, 1)),
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace(source, old, updated):
    if source.count(old) != 1:
        raise ValueError(f"Ancre de la sonde absente ou ambiguë {old}")
    return source.replace(old, updated)


def fixtures(contract):
    def pad(dims):
        return (1,) * (5 - len(dims)) + dims

    def cpp_array(values):
        return "{" + ", ".join(str(x) for x in values) + "}"

    def row(name, source, output, push, dispatch, width):
        arrays = (pad(source), pad(output), push, dispatch)
        return f'  {{{json.dumps(name)}, ' + ", ".join(map(cpp_array, arrays)) + f", {width}}},"

    rows = []
    for name, source, requested, expected, strides, groups in CASES:
        dims, push, dispatch = plan_expand(source, requested)
        expected_words = (math.prod(expected), *pad(expected), *strides)
        if (dims, push, dispatch) != (expected, struct.pack("<11I", *expected_words), groups):
            raise ValueError(f"Contrat Expand différent pour {name}")
        if contract is None or not name.startswith("/"):
            rows.append(row(name, source, dims, push, dispatch, 16 if name.startswith("/") else 0))
    if contract is not None:
        records = json.loads(contract.read_text())["dispatches"]
        names = {record["node"] for record in records}
        if len(records) != 23 or len(names) != 23 or not {"/Expand", "/aligner/Expand_3"} <= names:
            raise ValueError("Inventaire incomplet des Expand de TemporalFix S1")
        for record in records:
            source = tuple(record["inputs"])
            dims, push, dispatch = plan_expand(source, tuple(record["requested"]))
            width = {10: 16, 1: 32}[record["type"]]
            if (list(dims), push.hex(), list(dispatch), f"expand{width}") != (
                record["outputs"], record["push_le"], record["grid"], record["shader"]
            ):
                raise ValueError(f"Contrat ORT différent pour {record['node']}")
            rows.append(row(record["node"], source, dims, push, dispatch, width))
    if plan_expand((1, 3), (0, 3)) != ((0, 3), b"", (0, 0, 0)):
        raise ValueError("La sortie vide exige une dispatch absente")
    try:
        plan_expand((2, 3), (5, 3))
    except ValueError:
        pass
    else:
        raise ValueError("La forme incompatible est acceptée")
    return "\n".join(rows) + "\n"


def probe_source():
    raw = BASE.read_text()
    raw = raw[:raw.index("U raw(")]
    raw = raw[:raw.index("constexpr std::size_t kMaxBytes")] + raw[raw.index("Uuid parse_uuid("):]
    raw = raw[:raw.index("U pattern(")] + raw[raw.index("struct Pipeline {"):]
    raw = replace(raw, '#include "kernels/ref/half.h"\n', "")
    raw = replace(raw, "using kirari::kernels::ref::float_to_half;\n", "")
    raw = replace(raw, "using kirari::kernels::ref::half_to_float;\n", "")
    raw = replace(raw, "Kirari MLIR conv parity", "Kirari GLSL Expand parity")
    raw = replace(raw, "  VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};\n", "")
    raw = replace(raw, " v11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &v12};", " v11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};")
    raw = replace(raw, "(v11.storageBuffer16BitAccess && v12.shaderFloat16)", "v11.storageBuffer16BitAccess")
    raw = replace(raw, "SSBO/arithmétique FP16 absents", "Stockage SSBO 16 bits absent")
    raw = replace(raw, "  v12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};\n", "")
    raw = replace(raw, "  v11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &v12};", "  v11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};")
    raw = replace(raw, " = v12.shaderFloat16 = half;", " = half;")
    raw = replace(raw, "struct Pipeline {", "using Push = std::array<std::uint8_t, 44>;\nstruct Pipeline {")
    raw = replace(raw, "const Fixture& f, std::span<MappedBuffer* const> buffers) {",
                  "const std::vector<U>& shader_words, std::span<MappedBuffer* const> buffers,\n"
                  "               const Push& push, const Tile& dispatch) {")
    raw = replace(raw, "    pl.pSetLayouts = &descriptor_layout;", """    pl.pSetLayouts = &descriptor_layout;
    const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push)};
    pl.pushConstantRangeCount = 1;
    pl.pPushConstantRanges = &range;""")
    raw = replace(raw, "f.shader.size()", "shader_words.size()")
    raw = replace(raw, "f.shader.data()", "shader_words.data()")
    raw = replace(raw, 'pc.stage.pName = "conv";', 'pc.stage.pName = "main";')
    raw = replace(raw, "    pc.flags = VK_PIPELINE_CREATE_DISPATCH_BASE_BIT;\n", "")
    raw = replace(raw, "    for (const Tile& tile : f.tiles) vkCmdDispatchBase(command, tile[0], tile[1], tile[2], 1, 1, 1);",
                  """    vkCmdPushConstants(command, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push), push.data());
    vkCmdDispatch(command, dispatch[0], dispatch[1], dispatch[2]);""")
    return raw + '}  // namespace\n#include "' + str(HERE / "fixture.inc") + '"\n'


def build(contract):
    BUILD.mkdir(exist_ok=True)
    (BUILD / "cases.inc").write_text(fixtures(contract))
    source = BUILD / "probe.cpp"
    source.write_text(probe_source())
    shader_source = CONVERTER / "expand.comp"
    commands = []
    for output, defines in zip(SHADERS, [["-DKIRARI_EXPAND_HALF=1"], []], strict=True):
        commands.extend((
            ["glslangValidator", "-V", "--target-env", "vulkan1.2", "-S", "comp",
             *defines, "-o", output, shader_source],
            ["spirv-val", "--target-env", "vulkan1.2", output],
        ))
    vulkan_headers = Path(os.environ.get("KIRARI_DEPS_PREFIX", "/home/ta2b/ajp-deps")) / "include"
    commands.append(["c++", "-std=c++23", "-O2", "-DNDEBUG", "-Wall", "-Wextra", "-Wpedantic",
                     "-Werror", "-Wno-missing-field-initializers", f"-I{BUILD}", f"-I{ROOT / 'src'}",
                     f"-I{vulkan_headers}", source, "-Wl,-l:libvulkan.so.1", "-o", EXE])
    commands = [[str(arg) for arg in command] for command in commands]
    with (BUILD / "build.log").open("w") as log:
        for command in commands:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=30)
    preflight = subprocess.check_output([EXE, "--check", *SHADERS], text=True, timeout=15)
    receipt = json.loads(preflight)
    receipt.update(gpu_accessed=False, commands=commands,
                   artifacts={p.name: sha(p) for p in (EXE, *SHADERS)}, source_sha256=sha(shader_source),
                   s1_contract_sha256=sha(contract) if contract else None)
    (BUILD / "preflight.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(preflight, end="")


def run(uuid, output):
    if not re.fullmatch(r"[0-9a-fA-F]{32}", uuid):
        raise ValueError("deviceUUID Vulkan requis en 32 caractères hexadécimaux")
    artifacts = {p.name: sha(p) for p in (EXE, *SHADERS)}
    preflight = json.loads((BUILD / "preflight.json").read_text())
    if preflight["artifacts"] != artifacts:
        raise ValueError("Les artefacts diffèrent du prévol CPU")
    uid = os.getuid()
    shared = Path(f"/run/user/{uid}/kirari-banc-zml-{uid}.lock")
    project = ROOT / "build/chantier-nvidia/rtx.lock"
    with shared.open("rb") as first, project.open("rb") as second:
        for lock in (first, second):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with output.open("x") as receipt:
            command = [str(EXE), "--run-local-authorized", uuid, *map(str, SHADERS)]
            result = dict(uuid=uuid, artifacts=artifacts, command=command)
            try:
                process = subprocess.run(command, capture_output=True, text=True, timeout=30)
                result.update(returncode=process.returncode, stdout=process.stdout, stderr=process.stderr)
            except subprocess.TimeoutExpired as error:
                result.update(returncode=124, stdout=(error.stdout or b"").decode(errors="replace"),
                              stderr=(error.stderr or b"").decode(errors="replace"), timeout_seconds=30)
            receipt.write(json.dumps(result, indent=2) + "\n")
    print(result["stdout"], end="")
    print(result["stderr"], end="", file=sys.stderr)
    return result["returncode"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--build", action="store_true", help="compile et vérifie sans ouvrir Vulkan")
    action.add_argument("--run-local-authorized", metavar="UUID", help="exécute sous les deux verrous GPU")
    parser.add_argument("--output", type=Path, help="nouveau reçu JSON d'exécution GPU")
    parser.add_argument("--s1-contract", type=Path, help="reçu ORT 23 nœuds, à inclure au prévol")
    args = parser.parse_args()
    if args.build:
        build(args.s1_contract)
        return 0
    if not args.output:
        parser.error("--output est obligatoire pour l'exécution GPU")
    try:
        return run(args.run_local_authorized, args.output)
    except BlockingIOError:
        parser.exit(1, "Un autre essai détient déjà un verrou GPU.\n")


if __name__ == "__main__":
    sys.exit(main())
