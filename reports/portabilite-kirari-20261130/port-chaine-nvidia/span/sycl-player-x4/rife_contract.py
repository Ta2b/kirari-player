#!/usr/bin/env python3
"""Extrait l'ABI des six programmes RIFE 4.25 B2 et vérifie les ordres de rejeu."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import subprocess


HERE = Path(__file__).resolve().parent
RECIPE = HERE.parents[2] / "graph-recipe-probe/rife-replay"
ROOT = Path(subprocess.check_output(
    ["git", "-C", HERE, "rev-parse", "--show-toplevel"], text=True).strip())
BUILD = ROOT / "build/chantier-nvidia/upgrade-11.5-20261130"
ARTIFACTS = BUILD / "rife-motion-b2-reader-v1/profile/profil/.cache/kirari/engines/vulkan"
INSPECT = BUILD / "slang-chaine-x4/build-v2/dispatches"
ORDER = ("E", "B0", "B1", "B2", "B3", "B4")
GLUE = {
    "cast": ("rife_motion_b2_cast", ["f16", "f32"], 1, []),
    "entry": ("rife_motion_b2_entry", ["f16", "f32", "f32"], 5, []),
    "glue1": ("rife_motion_b2_glue_early", ["f16", "f32", "f32", *["f32"] * 4], 20, []),
    "glue2": ("rife_motion_b2_glue_early", ["f16", "f32", "f32", *["f32"] * 4], 20, []),
    "glue3": ("rife_motion_b2_glue_late", ["f16", "f32", "f16", *["f32"] * 3, "f16"], 20, []),
    "glue4": ("rife_motion_b2_glue_late", ["f16", "f32", "f16", *["f32"] * 3, "f16"], 20, []),
    "finish": ("rife_motion_b2_finish", ["f16"] * 5, 4, [1, 0]),
}
PERMUTATIONS = {
    "net_copy": (29, [0, 0]),
    "net_copy_f16": (29, [1, 1]),
    "net_depth_space": (13, [0, 0, 0]),
    "net_depth_space_f16": (13, [1, 1, 0]),
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def inspect(path, exe, expected):
    require(digest(path) == expected["artifact_sha256"], f"artefact différent : {path}")
    metadata, *lines = subprocess.check_output([exe, path], text=True).splitlines()
    model, model_sha = metadata.split("\t")
    require(model_sha == expected["replay_sha256"], f"ONNX inattendu : {model}")
    shader_hashes = {}
    dispatches = []
    for line in lines:
        kind, shader, *fields = line.split("\t")
        if kind == "hash":
            shader_hash, = fields
            shader_hashes[shader] = shader_hash
        else:
            require(kind == "dispatch" and len(fields) == 8, f"ligne invalide : {line}")
            node, bindings, push, subgroup, gx, gy, gz = map(int, fields[:-1])
            constants = [int(value) for value in fields[-1].split(",") if value]
            dispatches.append({"shader": shader, "node_id": node, "bindings": bindings,
                               "push_words": push, "subgroup": subgroup, "groups": [gx, gy, gz],
                               "constants": constants})
    require(len(dispatches) == len(expected["dispatches"]), f"taille du programme : {model}")
    require(set(shader_hashes) == {row["shader"] for row in dispatches}, f"catalogue des shaders : {model}")
    for actual, old in zip(dispatches, expected["dispatches"], strict=True):
        require(all(actual[field] == old[field] for field in ("shader", "node_id", "bindings", "groups", "subgroup")),
                f"dispatch différent : {model}, {old}")
        if actual["shader"] in PERMUTATIONS:
            words, constants = PERMUTATIONS[actual["shader"]]
            require(actual["bindings"] == 2 and actual["push_words"] == words and actual["constants"] == constants,
                    f"ABI de permutation différente : {model}, {actual}")
    return {"model": model, "onnx_sha256": model_sha, "artifact_sha256": expected["artifact_sha256"],
            "io": expected["replay_io"], "shader_hash_fnv64": shader_hashes, "dispatches": dispatches}


def prepare(arguments):
    source = arguments.inventory.read_bytes()
    reference = json.loads(source)
    artifacts = reference["onnx_and_vulkan"]
    require(set(artifacts) == set(ORDER), "morceaux RIFE inattendus")
    programs = {piece: inspect(arguments.artifacts / artifacts[piece]["artifact"], arguments.inspect,
                               artifacts[piece]) for piece in ORDER}
    contracts = defaultdict(Counter)
    variants = []
    for program in programs.values():
        for dispatch in program["dispatches"]:
            abi = (dispatch["bindings"], dispatch["push_words"], len(dispatch["constants"]), dispatch["subgroup"])
            contracts[dispatch["shader"]][abi] += 1
    for variant in reference["vulkan_variants"]:
        kinds = Counter()
        for stage in variant["stages"]:
            piece = stage.partition("(")[0]
            if piece in programs:
                kinds.update(row["shader"] for row in programs[piece]["dispatches"])
            elif stage in GLUE:
                kinds[GLUE[stage][0]] += 1
            else:
                require(stage == "shift(B→A)", f"étape inconnue : {stage}")
                kinds["vkCmdCopyBuffer"] += 1
        require(sum(kinds.values()) == variant["dispatches"] + variant["copies"] and
                kinds["vkCmdCopyBuffer"] == variant["copies"], f"ordonnancement divergent : {variant}")
        variants.append({**variant, "shader_dispatches": dict(sorted(kinds.items()))})
    require(len(variants) == 6 and {(v["encode"], v["first_block"]) for v in variants} ==
            {(mode, start) for mode in ("Both", "Second", "None") for start in (0, 2)},
            "modes d'encodage ou premier bloc inattendus")
    receipt = {
        "scope": "RIFE 4.25 B2 mouvement, frontières E/B0–B4 à 1088×1920",
        "inventory_sha256": hashlib.sha256(source).hexdigest(),
        "artifact_reader_sha256": digest(arguments.inspect),
        "programs": programs,
        "shader_abi": {
            name: [{"bindings": k[0], "push_words": k[1], "specialization_words": k[2],
                    "subgroup": k[3], "dispatches": count} for k, count in sorted(rows.items())]
            for name, rows in sorted(contracts.items())
        },
        "glue_shader_abi": {
            name: {"shader": shader, "storage_by_binding": storage, "push_words": push,
                   "specialization_words_for_motion": constants}
            for name, (shader, storage, push, constants) in GLUE.items()
        },
        "variants": variants,
        "warp_and_blend": "aval du volume flot et masque, séparé du graphe B2",
    }
    with arguments.out.open("x") as stream:
        json.dump(receipt, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--inventory", type=Path, default=RECIPE / "rife-425-replay-v1.json")
    cli.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    cli.add_argument("--inspect", type=Path, default=INSPECT)
    prepare(cli.parse_args())
