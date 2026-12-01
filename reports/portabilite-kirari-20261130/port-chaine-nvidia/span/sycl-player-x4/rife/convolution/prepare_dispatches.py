#!/usr/bin/env python3
"""Dérive les liaisons et mots push clspv des 90 dispatchs de calcul RIFE certifiés."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


FAMILIES = {
    "net_conv": ("conv32", 7, 38, 46),
    "net_conv_f16": ("conv16", 7, 38, 2),
    "net_conv_coopmat_f16": ("matrix16", 6, 40, 26),
    "net_conv_reduce": ("reduce32", 6, 38, 16),
}
PROGRAMS = ("E", "B0", "B1", "B2", "B3", "B4")
ACTIVATIONS = {(0, 0), (2, 0x3E4CCCCD)}


def need(condition, detail):
    if not condition:
        raise ValueError(detail)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lower(dispatch):
    c = dispatch["constants"]
    source = dispatch["shader"]
    dest, bindings, words, _ = FAMILIES[source]
    gx, gy, gz = dispatch["groups"]
    need(dispatch["bindings"] == bindings and dispatch["push_words"] == 0 and
         len(c) == words and dispatch["subgroup"] == 0, "interface du témoin")
    need(c[9] == 1 and c[24] == 1 and c[20:22] == [1, 1] and c[27:29] == [0, 0]
         and tuple(c[25:27]) in ACTIVATIONS and c[29] in (0, 1), "opérateur hors du contrat B2")
    need(all(0 < c[i] < 65536 for i in range(10, 20)) and all(c[i] in (0, 1) for i in (3, 4, 5)),
         "dimensions et dispositions non prises en charge")
    need(all(c[i] <= 1 for i in (22, 23)) and all(c[i] in (1, 2) for i in (18, 19)),
         "pas de convolution hors contrat")
    input_shape = [*c[10:13], c[3], c[6]]
    output_shape = [*c[13:16], c[4], c[7]]
    residual_shape = [*c[13:16], c[5], c[8]]
    need(c[3] == 0 or c[6] >= c[10], "pas de canaux d'entrée")
    need(not c[29] or c[5] == 0 or c[8] >= c[13], "pas de canaux résiduels")
    stage = c[16:20] + c[22:24]
    split = 1
    shuffle = 1
    halo = bias_first = chunk = 0

    if dest == "matrix16":
        need(c[0:2] == [1, 1] and c[2] == c[29] and c[3:5] == [1, 1]
             and c[34:37] == [0, 0, 0] and c[39] == 0, "précision, poids ou épilogue matrice hors contrat")
        chunk, bias_first, halo = c[33], c[37], c[38]
        need(chunk in (16, 32, 64) and (c[10] + 15) // 16 * 16 % chunk == 0
             and bias_first in (0, 1) and halo in (0, 1), "rangements de poids matrice")
        selected = [0, 1, 2, 4, 5]
    else:
        need(c[30] == 4 and c[34:37] == [0, 0, 0], "poids Direct16 ou épilogue hors contrat")
        split = c[37]
        shuffle = c[33] or 1
        need(split in (1, 4, 8) and shuffle in (1, 2) and c[13] % (shuffle * shuffle) == 0,
             "découpe de K ou réarrangement hors contrat")
        if dest == "conv16":
            need(c[0:3] == [1, 1, 0] and split == shuffle == 1 and c[29] == 0,
                 "stockage FP16 hors contrat")
            selected = [0, 1, 2, 5]
        else:
            need(c[0:3] == [0, 0, 0], "stockage FP32 hors contrat")
            selected = [1, 2, 4, 5] if dest == "reduce32" else [0, 1, 2, 4, 6 if split > 1 else 5]

    need(c[4] == 0 or c[7] >= c[13] // (shuffle * shuffle), "pas de canaux de sortie")
    if dest == "reduce32":
        need(split > 1 and gz == 1 and gx * gy * 256 >= c[13] * c[14] * c[15],
             "grille de réduction trop petite")
        push = [*output_shape, *residual_shape, split, c[29], shuffle, c[26]]
        groups = [gx, gy, gz]
    else:
        push = [*input_shape, *output_shape, *residual_shape, *stage,
                split, shuffle, c[29], chunk, halo, bias_first, c[26]]
        groups = [(c[15] + 63) // 64, c[14], c[13] * split]
        if dest != "matrix16":
            blocks = (c[13] + 15) // 16
            need(c[31] in (64, 128) and c[32] in (1, 2, 4) and gy == c[14] and gz == blocks * split
                 and gx == (c[15] + c[31] * c[32] - 1) // (c[31] * c[32]), "grille direct du témoin")
    need(all(0 < dim <= 65535 for dim in groups), "grille portable trop grande")
    return {"node_id": dispatch["node_id"], "source_shader": source, "portable_shader": dest,
            "stock_groups": dispatch["groups"], "groups": groups,
            "source_binding_indices": selected, "push_u32": push}


def prepare(arguments):
    source = json.loads(arguments.contract.read_text())
    need(set(source["programs"]) == set(PROGRAMS), "morceaux RIFE incomplets")
    receipt = {"contract_sha256": sha(arguments.contract), "shaders": {}, "pieces": {}}
    counts = Counter()
    for piece in PROGRAMS:
        program = source["programs"][piece]
        lowered = []
        for dispatch in program["dispatches"]:
            name = dispatch["shader"]
            if name in FAMILIES:
                lowered.append(lower(dispatch))
                counts[name] += 1
            else:
                need(name in {"net_copy", "net_copy_f16", "net_depth_space", "net_depth_space_f16"},
                     f"shader RIFE hors inventaire : {name}")
        receipt["pieces"][piece] = {"artifact_sha256": program["artifact_sha256"], "dispatches": lowered}
    need(counts == {name: abi[-1] for name, abi in FAMILIES.items()}, "couverture incomplète")
    for name in sorted({v[0] for v in FAMILIES.values()}):
        info = json.loads((arguments.shaders / f"{name}.abi.log").read_text())
        need(sha(arguments.shaders / f"{name}.spv") == info["shader_sha256"], f"shader modifié : {name}")
        receipt["shaders"][name] = info
    for piece in receipt["pieces"].values():
        for dispatch in piece["dispatches"]:
            shader = receipt["shaders"][dispatch["portable_shader"]]
            need(len(dispatch["push_u32"]) == shader["push_words"] and
                 len(dispatch["source_binding_indices"]) == shader["descriptor_count"], "adaptation incompatible")
    receipt["counts"] = dict(counts)
    receipt["gpu_executed"] = False
    with arguments.out.open("x") as stream:
        json.dump(receipt, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("contract", type=Path)
    cli.add_argument("shaders", type=Path)
    cli.add_argument("out", type=Path)
    prepare(cli.parse_args())
