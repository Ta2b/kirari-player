#!/usr/bin/env python3
"""Reconstruit et vérifie les shaders RIFE 4.25 MLIR pour l'interface B2."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess

from rife_convolution import Convolution
from rife_kernels import FLOAT_TYPES, cast_input, copy, depth_space, entry, glue, motion_finish

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
UPGRADE = ROOT / "build/chantier-nvidia/upgrade-11.5-20261130"
TOOLS = ROOT / "build/chantier-nvidia/portable-toolchains-v1/llvm23/bin"
CACHE = UPGRADE / "rife-motion-b2-reader-v1/profile/profil/.cache/kirari/engines/vulkan"
INVENTORY = HERE.parent / "rife-replay/rife-425-replay-v1.json"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def need(condition, message):
    if not condition:
        raise ValueError(message)


def reader(out):
    db = json.loads((UPGRADE / "build/compile_commands.json").read_text())
    spec = next(row for row in db if row["file"].endswith("/net_artifact.cpp"))
    compile_words = shlex.split(spec["command"])
    compile_words = compile_words[:compile_words.index("-o")]
    executable = out / "artifact_contract"
    cmd = [*compile_words, "-Werror", str(HERE / "artifact_contract.cpp"), spec["output"], "-o", str(executable)]
    subprocess.run(cmd, check=True, timeout=30)
    return executable


def read_artifact(executable, reference):
    path = CACHE / reference["artifact"]
    need(sha(path) == reference["artifact_sha256"], f"Empreinte de {path}")
    model_hash, *rows = subprocess.check_output([executable, path], text=True, timeout=20).splitlines()
    need(model_hash == reference["replay_sha256"], f"Modèle de {path}")
    result = []
    for line, expected in zip(rows, reference["dispatches"], strict=True):
        node_id, node, shader, gx, gy, gz, subgroup, bindings, *words = shlex.split(line)
        basic = {"node_id": int(node_id), "node": node, "shader": shader, "groups": list(map(int, (gx, gy, gz))),
                 "subgroup": int(subgroup), "bindings": int(bindings)}
        need(basic == expected, f"Contrat de {node}")
        detail = tuple(map(int, words))
        end = 2 * int(bindings)
        linked = [list(detail[i:i + 2]) for i in range(0, end, 2)]
        last = end + 1 + detail[end]
        constants = list(detail[end + 1:last])
        push = list(detail[last + 1:])
        need(len(push) == detail[last], f"Push de {node}")
        result.append({**basic, "linked": linked, "constants": constants, "push": push})
    return result


def linears(row):
    name, const, push = (row[key] for key in ("shader", "constants", "push"))
    if name not in ("net_copy", "net_copy_f16", "net_depth_space", "net_depth_space_f16"):
        return None, None
    dtypes = tuple(FLOAT_TYPES[v] for v in const[:2])
    if name.startswith("net_copy"):
        perm = push[28]
        need(sorted((perm >> (axis * 2)) & 3 for axis in range(4)) == [0, 1, 2, 3], str(row))
        return f"{name}_{const[0]}{const[1]}_{perm:02x}", copy(dtypes, perm)
    mode = const[2]
    need(mode in range(4) and push[12] > 0, str(row))
    return f"{name}_{const[0]}{const[1]}_{mode}", depth_space(dtypes, mode)


def compile_kernel(out, name, kernel):
    folder = out / name
    folder.mkdir(exist_ok=True)
    source = folder / "gpu.mlir"
    container = folder / "container.mlir"
    dialect = folder / "spirv.mlir"
    binary = folder / "shader.spv"
    source_text, vce = kernel.text()
    source.write_text(source_text)
    subprocess.run([TOOLS / "mlir-opt", source, "--verify-each", "--canonicalize", "--convert-gpu-to-spirv",
                    "--spirv-lower-abi-attrs", "-o", container], check=True, timeout=30)
    lowered = container.read_text()
    fragment = lowered[lowered.index("  spirv.module"):lowered.index("  gpu.module")].strip()
    token = "Logical GLSL450 {"
    need(fragment.count(token) == 1, f"Module SPIR-V de {name}")
    fragment = fragment.replace(token, f"Logical GLSL450 requires {vce} {{", 1)
    if kernel.push_words:
        slot = len(kernel.buffers)
        token = f"@main_arg_{slot} bind(0, {slot})"
        need(fragment.count(token) == 1, f"Interface de push de {name}")
        fragment = fragment.replace(token, f"@main_arg_{slot}", 1)
    read_only = sorted(set(range(len(kernel.buffers))) - kernel.writes)
    for slot in read_only:
        token = f"@main_arg_{slot} bind(0, {slot})"
        need(fragment.count(token) == 1, f"Interface de lecture de {name}")
        fragment = fragment.replace(token, f"{token} {{non_writable}}", 1)
    # L'arithmétique précise des shaders de référence garde la séparation mul/add.
    if name.startswith("rife_motion_b2_"):
        fragment = re.sub(r"( = spirv\.F(?:Add|Sub|Mul) [^\n]+?)( : f32)$",
                          r"\1 {no_contraction} \2", fragment, flags=re.MULTILINE)
    dialect.write_text(fragment + "\n")
    subprocess.run([TOOLS / "mlir-translate", "--no-implicit-module", "--serialize-spirv", dialect, "-o", binary],
                   check=True, timeout=30)
    subprocess.run(["spirv-val", "--target-env", "vulkan1.3", binary], check=True, timeout=30)
    assembly = subprocess.check_output(["spirv-dis", binary], text=True, timeout=15)
    slots = sorted(map(int, re.findall(r"\bBinding (\d+)", assembly)))
    marked = sorted(map(int, re.findall(r"OpDecorate %main_arg_(\d+) NonWritable", assembly)))
    need(marked == read_only, f"Liaisons en lecture seule de {name}")
    group = " ".join(map(str, kernel.local))
    need(slots == list(range(len(kernel.buffers))) and 'OpEntryPoint GLCompute %main "main"' in assembly
         and f"OpExecutionMode %main LocalSize {group}" in assembly
         and (" StorageBuffer16BitAccess" in assembly) == ("f16" in kernel.buffers)
         and (len(re.findall(r"OpVariable .* PushConstant", assembly)) == int(bool(kernel.push_words))),
         f"Vérification ABI de {name}")
    if name.startswith("net_conv") and not name.startswith("net_conv_reduce"):
        need(" OpLoopMerge" in assembly and " Fma " in assembly, f"Convolution MLIR de {name}")
    if name.startswith("rife_motion_b2_") and name != "rife_motion_b2_cast":
        need(" NoContraction" in assembly, f"Contraction flottante de {name}")
    return {"gpu_mlir_sha256": sha(source), "spirv_mlir_sha256": sha(dialect), "spirv_sha256": sha(binary),
            "buffer_types": kernel.buffers, "writes": sorted(kernel.writes), "local_size": kernel.local, "push_words": kernel.push_words}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(exist_ok=True)
    executable = reader(out)
    ref = json.loads(INVENTORY.read_text())
    catalog = {}
    pieces = {}
    for name, reference in ref["onnx_and_vulkan"].items():
        dispatches = read_artifact(executable, reference)
        for row in dispatches:
            variant, kernel = linears(row)
            groups = row["groups"]
            if not variant:
                conv = Convolution(row)
                key = hashlib.sha256(json.dumps(row["constants"]).encode()).hexdigest()[:16]
                variant, kernel = f'{row["shader"]}_{key}', conv.kernel()
                groups = conv.groups()
            catalog.setdefault(variant, kernel)
            row["mlir_groups"] = groups
            row["mlir_variant"] = variant
        pieces[name] = {"artifact_sha256": reference["artifact_sha256"], "nodes": reference["nodes"],
                        "dispatches": dispatches}
    catalog.update({"rife_motion_b2_cast": cast_input(), "rife_motion_b2_entry": entry(),
                    "rife_motion_b2_finish": motion_finish()})
    catalog.update({f"rife_motion_b2_glue{k}": glue(k) for k in range(1, 5)})
    shaders = {name: compile_kernel(out, name, kernel) for name, kernel in catalog.items()}
    stages = {"cast": "rife_motion_b2_cast", "shift(B→A)": "vkCmdCopyBuffer",
              "entry": "rife_motion_b2_entry", **{f"glue{k}": f"rife_motion_b2_glue{k}" for k in range(1, 5)},
              "finish": "rife_motion_b2_finish"}
    census = Counter()
    for piece in pieces.values():
        for row in piece["dispatches"]:
            census[row["shader"]] += 1
    receipt = {"target": "RIFE 4.25 motion B2 1920x1088", "gpu_accessed": False, "inventory_sha256": sha(INVENTORY),
               "original_dispatch_census": dict(census), "pieces": pieces, "outside_pieces": stages,
               "variants": ref["vulkan_variants"], "compiled_shaders": shaders}
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")
    print(f"{len(shaders)} shaders MLIR vérifiés, {sum(census.values())} dispatchs réseaux inventoriés")


if __name__ == "__main__":
    main()
