#!/usr/bin/env python3
"""Vérifie les Gather contigus de TemporalFix avec les vrais abaissements, sur processeur."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from prepare import compile_runner, sha


CASES = {
    "/Gather_6": ((1, 7, 3, 540, 960), 3),
    "/Gather_7": ((1, 7, 4, 540, 960), 3),
    "/Gather_8": ((1, 7, 3, 540, 960), [0, 1, 2, 4, 5, 6]),
    "/Gather_9": ((1, 7, 4, 540, 960), [0, 1, 2, 4, 5, 6]),
    **{f"/Gather_{11 + i}": ((1, 6, 1, 1, 1), i) for i in range(6)},
}


def shaders(out):
    base = Path(__file__).resolve().parents[1] / "expand.comp"
    source = base.read_text()
    old = "  destination.data[index] = source_data.data[input_index];"
    if source.count(old) != 1 or source.count("layout(push_constant,") != 1:
        raise ValueError("Ancre de copie brute absente ou ambiguë")
    source = source.replace("layout(push_constant,", """layout(constant_id = 0) const uint SOURCE_BASE = 0;
layout(constant_id = 1) const uint DESTINATION_BASE = 0;
layout(push_constant,""").replace(old, "  destination.data[DESTINATION_BASE + index] = source_data.data[SOURCE_BASE + input_index];")
    shader = out / "gather.comp"
    shader.write_text(source)
    results = {}
    for precision, defines in ((16, ["-DKIRARI_EXPAND_HALF=1"]), (32, [])):
        module = out / f"gather-{precision}.spv"
        for command in (["glslangValidator", "-V", "--target-env", "vulkan1.2", "-S", "comp",
                         *defines, "-o", module, shader], ["spirv-val", "--target-env", "vulkan1.2", module]):
            subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=15)
        results[module.name] = sha(module)
    return results


def check_audit(log):
    scenarios = {}
    for line in log.splitlines():
        kind, first, *rest = line.split()
        if kind == "profil":
            key = int(first), int(rest[0])
            rows = scenarios.setdefault(key, {})
        else:
            rows.setdefault(first, []).append((kind, *rest))
    if set(scenarios) != {(m, a) for m in (0, 1) for a in (4, 16, 256)}:
        raise ValueError("Profils matriciels ou alignements incomplets")
    proof = []
    for (matrix, alignment), rows in scenarios.items():
        if set(rows) != set(CASES):
            raise ValueError("Inventaire Gather incomplet")
        if rows["/Gather_6"] != [("vue", "9331200")]:
            raise ValueError("Le cadre central de l’entrée doit rester une vue à tous les alignements")
        proof.append(dict(matrix=bool(matrix), alignment=alignment,
                          views=sum(r[0][0] == "vue" for r in rows.values()),
                          dispatches=sum(sum(line[0] == "segment" for line in record) for record in rows.values())))
        for name, commands in rows.items():
            shape, indices = CASES[name]
            is_half = shape[-1] != 1
            width = 2 if is_half else 4
            dtype = np.uint16 if is_half else np.uint32
            codes = np.arange(np.prod(shape), dtype=np.uint32) * np.uint32(0x9E3779B9)
            codes = codes.astype(dtype).reshape(shape)
            expected = np.take(codes, indices, axis=1).ravel()
            actual = np.empty_like(expected)
            if commands[0][0] == "vue":
                _, offset = commands[0]
                if len(commands) != 1 or int(offset) % alignment != 0:
                    raise ValueError(f"Vue hors alignement {name}")
                begin = int(offset) // width
                actual[:] = codes.ravel()[begin:begin + expected.size]
            else:
                position = 0
                if isinstance(indices, list) and len(commands) != 2:
                    raise ValueError(f"Deux spans attendus pour {name}")
                for kind, shader, begin, destination, count in commands:
                    begin, destination, count = map(int, (begin, destination, count))
                    if kind != "segment" or shader != ("net_gather_f16" if is_half else "net_gather") or destination != position:
                        raise ValueError(f"Segment hors contrat {name}")
                    actual[destination:destination + count] = codes.ravel()[begin:begin + count]
                    position += count
                if position != expected.size:
                    raise ValueError(f"Sortie partielle {name}")
            if not np.array_equal(expected, actual):
                raise ValueError(f"Écart du plan Gather {name}")
    return proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    modules = shaders(out)
    commands = compile_runner(out, gather=True)
    runner = out / "runner"
    model = args.model.resolve()
    log = subprocess.check_output([runner, "--gather-audit", model], text=True, timeout=30)
    (out / "gather-audit.log").write_text(log)
    profiles = check_audit(log)
    blockers = subprocess.check_output([runner, "--full-blocker", model], text=True, timeout=30)
    (out / "full-blocker.log").write_text(blockers)
    receipt = dict(model_sha256=sha(model), gpu_accessed=False, profiles=profiles, modules=modules,
                   next_full_blocker=blockers.splitlines(), commands=commands)
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({key: value for key, value in receipt.items() if key != "commands"}))


if __name__ == "__main__":
    main()
