#!/usr/bin/env python3
"""Émet les tables de raccordement des 13 shaders clspv au vrai programme RIFE B2."""
import argparse
import hashlib
import json
from pathlib import Path
import struct


REORDER = {
    "net_copy": "rife_copy_u32",
    "net_copy_f16": "rife_copy_u16",
    "net_depth_space": "rife_depth_u32",
    "net_depth_space_f16": "rife_depth_u16",
}


def require(valid, reason):
    if not valid:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def literal(values):
    return "{" + ", ".join(str(x) for x in values) + "}"


def quote(text):
    return json.dumps(text, ensure_ascii=True)


def emit_words(assembly, output, namespace, *, named=False):
    lines = ["#pragma once", "#include <cstdint>", "#include <span>", "#include <string_view>",
             f"namespace {namespace} {{"]
    for name, file in assembly.items():
        data = file.read_bytes()
        words = struct.unpack(f"<{len(data)//4}I", data)
        require(words and words[0] == 0x07230203, f"SPIR-V invalide : {file}")
        lines.append(f"inline constexpr std::uint32_t {name}[]{{")
        for i in range(0, len(words), 8):
            lines.append("    " + ", ".join(f"0x{v:08x}U" for v in words[i:i+8]) + ",")
        lines.append("};")
    if named:
        lines.append("inline std::span<const std::uint32_t> words(std::string_view name) {")
        for name in assembly:
            lines.append(f'  if (name == "private_sycl_{name}") return {name};')
        lines.extend(["  return {};", "}"])
    lines.append("}")
    output.write_text("\n".join(lines) + "\n")


def emit_rules(contract, converted, output):
    lines = ["#pragma once", "namespace kirari::gpu::vk::net::private_sycl {"]
    ids = []
    for part, program in contract["programs"].items():
        require(program["artifact_sha256"] == converted["pieces"][part]["artifact_sha256"],
                f"artefact différent : {part}")
        mapped = iter(converted["pieces"][part]["dispatches"])
        rows = []
        for i, d in enumerate(program["dispatches"]):
            stem = f"{part}_{i}"
            generated = d["shader"] not in REORDER
            groups = d["groups"]
            if generated:
                lowered = next(mapped)
                require(lowered["node_id"] == d["node_id"] and lowered["source_shader"] == d["shader"]
                        and lowered["stock_groups"] == groups, "dispatch de calcul inattendu")
                shader = lowered["portable_shader"]
                groups = lowered["groups"]
                selected = lowered["source_binding_indices"]
                push = lowered["push_u32"]
            else:
                shader = REORDER[d["shader"]]
                selected = [0, 1]
                push = []
            arrays = {"constants": d["constants"], "bindings": selected}
            if push:
                arrays["push"] = push
            for name, words in arrays.items():
                lines.append(f"inline constexpr std::uint32_t {stem}_{name}[]{literal(words)};")
            keep_push = "false" if generated else "true"
            rule = ", ".join([quote(d["shader"]), quote(f"private_sycl_{shader}"), str(d["node_id"]),
                              literal(groups), stem + "_constants", stem + "_bindings",
                              stem + "_push" if push else "{}", keep_push, str(d["bindings"]), str(d["push_words"])])
            rows.append("    {" + rule + "},")
        require(next(mapped, None) is None, f"abaissement surnuméraire : {part}")
        lines.append(f"inline constexpr Rule {part}_rules[]{{")
        lines += rows
        lines.append("};")
        ids.append("    {" + ", ".join([quote(program["model"]), quote(program["onnx_sha256"]),
                                          quote(program["artifact_sha256"]), f"{part}_rules"]) + "},")
    lines.extend(["inline constexpr Piece pieces[]{", *ids, "};", "}"])
    output.write_text("\n".join(lines) + "\n")


def shader_set(path, names):
    files = {name: path / f"{name}.spv" for name in names}
    for name, file in files.items():
        proof = read(path / f"{name}.abi.log")
        require(sha(file) == proof["shader_sha256"], f"shader différent : {name}")
    return files


def generate(args):
    contract = read(args.contract)
    lowered = read(args.convolution / "dispatches.json")
    require(lowered["contract_sha256"] == sha(args.contract), "contrat d'abaissement différent")
    convolution = shader_set(args.convolution, lowered["shaders"])
    reorder = shader_set(args.reorder, REORDER.values())
    glue = shader_set(args.glue, ("cast", "entry", "early", "late", "finish"))
    emit_words(convolution | reorder, args.out / "net_spirv.generated.h", "kirari::gpu::vk::net::private_sycl",
               named=True)
    emit_words(glue, args.out / "mixed_spirv.h", "mixed_spirv")
    emit_rules(contract, lowered, args.out / "rules.generated.h")
    files = convolution | reorder | glue
    return {name: {"path": str(path), "sha256": sha(path)} for name, path in files.items()}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("contract", "convolution", "reorder", "glue", "out"):
        cli.add_argument(name, type=Path)
    print(json.dumps(generate(cli.parse_args()), indent=2))
