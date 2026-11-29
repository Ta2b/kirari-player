"""Compilation et mesure du cœur linéaire de C1 Balanced, avec les fenêtres dans une région GEMM."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

import c1_bords

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couche_span import cuda_environment, digest, records
from origine import audit_cuda_cubins
from pjrt_hlo import executable_fields, extract, fields
from serie import essai_exclusif
from span_gate_sdk.verifier import ids
from span_layer.memory import inspect_memory
from span_layer.porte_region import annotated, require


H, W, C = 540, 960, 64
START = W + 1
M = H * W - 2 * START
NAME = "Kirari_SPAN_Balanced_C1_Interieur"


def module(source, edges=False):
    act = "tensor<1x540x960x64xf16>"
    flat = "tensor<518400x64xf16>"
    rows = H * W if edges else M
    section = f"tensor<{rows}x64xf16>"
    patch = f"tensor<{rows}x576xf16>"
    weights, bias = "tensor<64x576xf16>", "tensor<64xf16>"
    body, tail = source.split("    %1 = stablehlo.convolution")
    require("tensor<64x3x3x64xf16>" in body and "    %0 = stablehlo.convert %cst_1" in body and
            "pad = [[1, 1], [1, 1]]" in tail and tail.count("stablehlo.maximum") == 1, "poids C1 attendus")
    body = body.replace("module @kirari_span_layer_direct", "module @kirari_span_c1_interieur")
    if not edges:
        body = body.replace(f" -> {act} {{", f" -> {section} {{")
    ops = [f"%flat = stablehlo.reshape %arg0 : ({act}) -> {flat}",
           f"%weight = stablehlo.reshape %cst_0 : (tensor<64x3x3x64xf16>) -> {weights}",
           '%result = "mhlo.fusion"(%flat, %weight, %0) ({',
           f"^bb0(%x: {flat}, %w: {weights}, %bias: {bias}):"]
    if edges:
        names, views = c1_bords.windows(H, W, C)
        ops.extend(views)
    else:
        names = []
        for y in range(3):
            for x in range(3):
                offset = y * W + x
                name = f"%s{y}{x}"
                names.append(name)
                ops.append(f"  {name} = stablehlo.slice %x [{offset}:{offset + M}, 0:64] : ({flat}) -> {section}")
    ops.extend([
        f'  %windows = stablehlo.concatenate {", ".join(names)}, dim = 1 : ({", ".join([section] * 9)}) -> {patch}',
        f"  %dot = stablehlo.dot_general %windows, %w, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : ({patch}, {weights}) -> {section}",
        f"  %b = stablehlo.broadcast_in_dim %bias, dims = [1] : ({bias}) -> {section}",
        f"  %sum = stablehlo.add %dot, %b : {section}",
        "  %zero = stablehlo.constant dense<0.0> : tensor<f16>",
        f"  %zeros = stablehlo.broadcast_in_dim %zero, dims = [] : (tensor<f16>) -> {section}",
        f"  %y = stablehlo.maximum %sum, %zeros : {section}",
        f'  "mhlo.return"(%y) : ({section}) -> ()',
        f'}}) {{fusion_kind = #mhlo<fusion_kind kCustom>}} : ({flat}, {weights}, {bias}) -> {section} loc("{NAME}")'])
    ops.extend(c1_bords.finish(H, W, C) if edges else [f"return %result : {section}"])
    return body + "\n".join("    " + op for op in ops) + tail[tail.index("\n  }"):]


def writes(path):
    writes = {}
    for tag, row in executable_fields(path):
        if tag != 13:
            continue
        thunk = dict(fields(row))
        if 36 not in thunk:
            continue
        name = bytes(dict(fields(thunk[1]))[1]).decode()
        arguments = [dict(fields(dict(fields(v))[1])) for k, v in fields(thunk[36]) if k == 1]
        flags = ids(dict(fields(thunk[36]))[2])
        writes[name] = [a.get(3, 0) for a, writable in zip(arguments, flags, strict=True) if writable]
    return writes


def check_executable(path, out, edges=False, accumulator="F32"):

    memory = inspect_memory(path)
    sass = audit_cuda_cubins(path, "/opt/cuda/bin/cuobjdump")
    hlo = extract(path)
    (out / "interieur.optimise.hlo.pb").write_bytes(hlo)
    computations = {}
    for k, payload in fields(hlo):
        if k != 3:
            continue
        desc = dict(fields(payload))
        computations[desc.get(5, 0)] = [dict(fields(inst)) for tag, inst in fields(payload) if tag == 2]
    entry = computations[dict(fields(hlo))[6]]
    main = [inst for inst in entry if inst[2] == b"fusion" and NAME in bytes(inst[1]).decode()]
    require(len(main) == 1, "fusion C1 absente de l’entrée")
    def children(instructions):
        for inst in instructions:
            yield inst
            for n in ids(inst.get(38, b"")):
                yield from children(computations[n])
    body = list(children([main[0]]))
    ops = Counter(bytes(i[2]).decode() for i in body)
    stats = {"operations_region": ops, "opérations_entrée": [bytes(i[2]).decode() for i in entry],
             "sass": sass, "mémoire": memory, "allocations_écrites": writes(path), "octets_im2col": M * 576 * 2}
    (out / "inspection.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    require(ops["slice"] >= 9 and ops["concatenate"] >= 1 and ops["dot"] >= 1,
            "neuf fenêtres, concaténation et GEMM attendus dans la région")
    temporary = sum(a["bytes"] for a in memory["allocations"] if not (a["parameter"] or a["constant"] or a["live_out"]))
    require(temporary < M * C * 2, f"allocation intermédiaire de {temporary} octets")
    require(not any(copy["bytes"] >= M * C * 2 for copy in memory["explicit_copies"]), "recopie de la carte")
    hmma = [record for record in sass if NAME in record["thunk"]]
    require(len(hmma) == 1 and hmma[0]["hmma"].get(f"HMMA.16816.{accumulator}", 0), f"région HMMA à accumulateur {accumulator} attendue")
    if edges:
        require(any(i[2] == b"scatter" for i in children(entry)), "scatter de correction absent")
        output, = memory["output_allocations"]
        assigned = stats["allocations_écrites"]
        require(output in assigned[hmma[0]["thunk"]] and any(output in v for k, v in assigned.items() if "scatter" in k),
                "le scatter et le GEMM doivent modifier la même allocation de sortie")
    else:
        require(len(sass) == 1, "plusieurs noyaux pour le cœur seul")
    return stats


def comparison(work, edges=False):
    # Le banc réutilise un tampon hôte à la taille du témoin. PJRT copie exactement le
    # volume de chaque exécutable. Les octets suivant M×64 sont exclus de la lecture.
    a = np.memmap(work / "direct.fp16", "<f2", "r").reshape(H * W, C)
    if edges:
        return c1_bords.comparison(a, np.memmap(work / "interieur.fp16", "<f2", "r"), H, W, C)
    b = np.memmap(work / "interieur.fp16", "<f2", "r", shape=(M, C))
    squared, peak, different = 0.0, 0.0, 0
    count, channels = 0, C
    for y in range(1, H - 1):
        first = y * W + 1
        length = W - 2
        diff = a[first:first + length].astype(np.float32) - b[first - START:first - START + length].astype(np.float32)
        require(np.isfinite(diff).all(), "erreur non finie")
        squared += np.square(diff, dtype=np.float64).sum()
        peak = max(peak, float(np.abs(diff).max()))
        different += np.count_nonzero(diff)
        count += length
    require(count == 515404, "surface de comparaison incorrecte")
    return {"pixels": count, "rmse": float(np.sqrt(squared / (count * channels))), "max_abs": peak,
            "composantes_différentes": int(different)}


def cache(module_path):
    key = 14695981039346656037
    for byte in module_path.read_bytes():
        key = (key ^ byte) * 1099511628211 & 0xFFFFFFFFFFFFFFFF
    return module_path.with_name(f"{module_path.name}.{key:016x}.0.pjrt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "direct", "entree", "plugin", "compile", "banc", "resultats"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--temp", type=Path, default=None)
    parser.add_argument("--bords", action="store_true", help="produire aussi les quatre bords dans la sortie NHWC complète")
    args = parser.parse_args()
    out = args.resultats.resolve()
    out.mkdir(exist_ok=True, parents=True)
    env = cuda_environment(args.plugin)
    env["LD_LIBRARY_PATH"] = (args.plugin.parents[2] / "zml-ld-library-path").read_text().strip()
    env["TF_CPP_VMODULE"] = env["ABSL_VMODULE"] = "autotuner=3,codegen_orchestrator=2"
    source = out / "interieur.mlir"
    metadata = {"M": H * W if args.bords else M, "bords": args.bords, "valide": (H - 2) * (W - 2), "xla_flags": env.get("XLA_FLAGS"),
                "empreintes": {k: digest(getattr(args, k)) for k in ("source", "direct", "entree", "plugin", "compile", "banc")}}
    with essai_exclusif():
        source.write_text(module(args.source.read_text(), args.bords))
        from jaxlib import _jax
        proto = _jax.mlir.mlir_module_to_xla_computation(source.read_text(), False, False).as_serialized_hlo_module_proto()
        marked = out / "interieur.hlo.pb"
        marked.write_bytes(annotated(proto, [NAME]))
        dest = cache(source)
        with (out / "compilation.log").open("w") as log:
            run = subprocess.run([args.compile, args.plugin, "hlo", marked, dest], stdout=log, stderr=subprocess.STDOUT, env=env)
        metadata["code_compilation"] = run.returncode
        if run.returncode:
            reason = re.findall(r"COMPILATION FAILED: (.*?) duration:", (out / "compilation.log").read_text())
            metadata["refus"] = Counter(reason)
        else:
            metadata["inspection"] = check_executable(dest, out, args.bords)
            with tempfile.TemporaryDirectory(dir=args.temp) as temporary:
                work = Path(temporary)
                (work / "interieur.mlir").symlink_to(source)
                cache(work / "interieur.mlir").symlink_to(dest)
                (work / "direct.mlir").symlink_to(args.source.resolve())
                cache(work / "direct.mlir").symlink_to(args.direct.resolve())
                (work / "entree.fp16").symlink_to(args.entree.resolve())
                names = ["direct", "interieur"]
                shape = [1, H, W, C]
                (work / "case.json").write_text(json.dumps({"variants": names, "inputs": [{"file": "entree.fp16", "shape": shape}],
                                                            "output": shape, "reuse_executables": True}))
                with (out / "mesure.tsv").open("w") as log:
                    subprocess.run([args.banc, "measure-fragment", args.plugin, work, "60", "12"],
                                   check=True, stdout=log, stderr=subprocess.STDOUT, env=env)
                metadata.update(memory_bytes={}, rounds=[])
                records(SimpleNamespace(passes=60), (out / "mesure.tsv").read_text(), metadata, names)
                metadata["comparaison"] = comparison(work, args.bords)
        (out / "rapport.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
        print(json.dumps({k: metadata[k] for k in ("code_compilation", "refus", "rounds", "comparaison") if k in metadata}, ensure_ascii=False))


if __name__ == "__main__":
    main()
