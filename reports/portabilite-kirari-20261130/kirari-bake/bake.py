#!/usr/bin/env python3
"""Convertit les ONNX Kirari avec PNNX et préqualifie leurs couches NCNN."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import onnx


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/bench/qualite"))
from fp32 import promote


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def input_shapes(model, pins):
    inputs = []
    initializers = {tensor.name for tensor in model.graph.initializer}
    for value in model.graph.input:
        if value.name in initializers:
            continue
        tensor = value.type.tensor_type
        shape = [dimension.dim_value for dimension in tensor.shape.dim]
        fixed = pins.pop(value.name, shape)
        if not fixed or len(shape) != len(fixed) or any(
            given <= 0 or (declared > 0 and declared != given)
            for declared, given in zip(shape, fixed, strict=True)
        ):
            raise ValueError(f"Forme d'entrée incompatible ou dynamique pour {value.name}: {fixed}")
        dtype = {
            onnx.TensorProto.FLOAT: "f32",
            onnx.TensorProto.FLOAT16: "f16",
        }.get(tensor.elem_type)
        if dtype is None:
            raise ValueError(f"Type ONNX d'entrée non pris en charge pour {value.name}: {tensor.elem_type}")
        inputs.append({"name": value.name, "shape": fixed, "dtype": dtype})
    if not inputs or pins:
        raise ValueError(f"Entrées ONNX introuvables: {list(pins)}")
    return inputs


def parse_pins(arguments):
    pins = {}
    for argument in arguments:
        name, shape = argument.split("=", 1)
        if name in pins:
            raise ValueError(f"Forme redéfinie pour {name}")
        pins[name] = [int(dimension) for dimension in shape.split("x")]
    return pins


def repair_param(path, recipe_path, source_sha):
    source_param_sha = sha256(path)
    recipe = json.loads(recipe_path.read_text())
    model = recipe.get("models", {}).get(source_sha)
    if recipe.get("schema") != 1 or not model or model["param_sha256"] != source_param_sha:
        raise ValueError("Recette manuelle incompatible avec les empreintes ONNX/PNNX")
    lines = path.read_text().splitlines()
    for edit in model["replace"]:
        old = edit["from"].split()
        new = edit["to"].split()
        matches = [index for index, line in enumerate(lines) if line.split() == old]
        if len(matches) != 1 or len(new) < 4:
            raise ValueError(f"Remplacement NCNN ambigu ou invalide: {edit['from']}")
        lines[matches[0]] = " ".join(new)
    path.write_text("\n".join(lines) + "\n")
    return {"recipe_sha256": sha256(recipe_path), "pnnx_param_sha256": source_param_sha,
            "replaced_layers": model["replace"]}


def save_package(args, param, weights, proof):
    with tempfile.TemporaryDirectory(prefix=".kirari-package-", dir=args.artifact_dir.parent) as temp:
        package = Path(temp) / "package"
        package.mkdir()
        shutil.copyfile(param, package / "model.param")
        shutil.copyfile(weights, package / "model.bin")
        shaders = []
        if args.shader:
            (package / "shaders").mkdir()
        for name, source in args.shader.items():
            path = Path("shaders") / f"{name}.spv"
            output = package / path
            for command in (
                [args.slangc, source, "-entry", "main", "-target", "spirv", "-profile", "spirv_1_0",
                 "-fp-mode", "precise", "-o", output],
                [args.spirv_val, "--target-env", "vulkan1.0", output],
            ):
                checked = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True,
                                         text=True, timeout=args.timeout)
                if checked.returncode:
                    raise ValueError(f"{name}: {checked.stderr[-2000:]}")
            shaders.append({"path": path.as_posix(), "source_sha256": sha256(source),
                            "sha256": sha256(output), "entry": "main", "target": "vulkan1.0"})
        receipt = {"schema": 1, "tools": args.tool_hashes, "audit": proof, "shaders": shaders}
        (package / "manifest.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")
        # Le dossier final ne devient visible qu'une fois tous les fichiers prêts.
        package.rename(args.artifact_dir)


def audit_model(args, name, source, expected_sha, pins):
    proof = {"graph": name, "source": str(source), "mode": args.precision}
    log_excerpt = ""
    try:
        proof["sha256"] = sha256(source)
        if expected_sha and proof["sha256"] != expected_sha:
            raise ValueError("Empreinte ONNX différente du reçu Kirari")
        model = onnx.load(source)
        proof["onnx_operators"] = dict(sorted(Counter(
            f"{node.domain or 'ai.onnx'}::{node.op_type}" for node in model.graph.node
        ).items()))
        if args.precision == "lift-fp32":
            model = promote(model)
        proof["inputs"] = input_shapes(model, parse_pins(pins))
        proof["onnx_outputs"] = [value.name for value in model.graph.output]
        with tempfile.TemporaryDirectory(prefix="kirari-bake-", dir=args.scratch) as temporary:
            work = Path(temporary)
            if args.precision == "lift-fp32":
                converted = work / "source-fp32.onnx"
                onnx.save(model, converted)
                proof["pnnx_source_sha256"] = sha256(converted)
            else:
                converted = source

            dimensions = ",".join(
                json.dumps(value["shape"], separators=(",", ":")) + value["dtype"]
                for value in proof["inputs"]
            )
            products = {
                "pnnxparam": "graph.pnnx.param", "pnnxbin": "graph.pnnx.bin",
                "pnnxpy": "graph_pnnx.py", "pnnxonnx": "graph.pnnx.onnx",
                "ncnnparam": "graph.ncnn.param", "ncnnbin": "graph.ncnn.bin",
                "ncnnpy": "graph_ncnn.py",
            }
            log_path = work / "pnnx.log"
            with log_path.open("wb") as log:
                process = subprocess.run(
                    [args.pnnx, converted, f"inputshape={dimensions}", "fp16=0", "device=cpu",
                     *(f"{key}={value}" for key, value in products.items())],
                    cwd=work, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    env={**os.environ, "OMP_NUM_THREADS": "1"}, timeout=args.timeout,
                )
            with log_path.open("rb") as log:
                log.seek(max(0, log_path.stat().st_size - 2400))
                log_excerpt = log.read().decode("utf-8", errors="replace")
            proof["pnnx_exit"] = process.returncode
            param = work / products["ncnnparam"]
            weights = work / products["ncnnbin"]
            if process.returncode or not param.is_file() or not weights.is_file():
                proof.update(status="conversion_failed", diagnostic=log_excerpt)
                return proof
            if args.param_recipe:
                proof["manual_param_recipe"] = repair_param(param, args.param_recipe, proof["sha256"])

            audited = subprocess.run(
                [args.audit, param, weights, *args.device],
                cwd=work, capture_output=True, text=True, timeout=args.timeout,
            )
            proof["ncnn"] = json.loads(audited.stdout)
            proof["audit_exit"] = audited.returncode
            if audited.returncode != 0 or proof["ncnn"].get("status") != "pass":
                proof.update(status="ncnn_rejected", diagnostic=audited.stderr[-2400:],
                             converter_log=log_excerpt)
                return proof
            for key, expected in (("inputs", proof["inputs"]), ("outputs", proof["onnx_outputs"])):
                if len(proof["ncnn"][key]) != len(expected):
                    raise ValueError(f"Nombre de {key} NCNN différent de l'ONNX")
            proof.update(status="audited", param_sha256=sha256(param), weights_sha256=sha256(weights))
            if args.artifact_dir:
                save_package(args, param, weights, proof)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        proof.update(status="error", diagnostic=str(error))
        if log_excerpt:
            proof["converter_log"] = log_excerpt
    return proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--corpus", type=Path, help="Reçu d'import ONNX Kirari")
    source.add_argument("--onnx", type=Path)
    parser.add_argument("--input", action="append", default=[], metavar="NOM=1xCxHxW")
    parser.add_argument("--pnnx", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--audit", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--precision", choices=("direct", "lift-fp32"), default="direct")
    parser.add_argument("--device", nargs=3, metavar=("INDEX", "VENDOR", "NAME"))
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--artifact-dir", type=Path, help="Nouveau dossier pour un paquet expérimental audité")
    parser.add_argument("--param-recipe", type=Path, help="Retouches PNNX épinglées au modèle")
    parser.add_argument("--shader", action="append", default=[], metavar="NOM=FICHIER.slang")
    parser.add_argument("--slangc", type=lambda value: Path(value).resolve())
    parser.add_argument("--timeout", type=int, default=60)
    args = parser.parse_args()
    if args.corpus and args.input:
        parser.error("--input est réservé à --onnx")
    if args.corpus and args.param_recipe:
        parser.error("--param-recipe est réservé à un modèle --onnx")
    if args.artifact_dir and (args.corpus or args.artifact_dir.exists()):
        parser.error("--artifact-dir exige --onnx et un nouveau dossier")
    if args.artifact_dir and not args.artifact_dir.parent.is_dir():
        parser.error("Le parent de --artifact-dir doit exister")
    shaders = {}
    for argument in args.shader:
        name, separator, source_path = argument.partition("=")
        if not separator or not source_path or not re.fullmatch(r"[a-zA-Z0-9_-]+", name) or name in shaders:
            parser.error("--shader attend un nom unique suivi du chemin source")
        shaders[name] = Path(source_path).resolve()
    args.shader = shaders
    args.spirv_val = shutil.which("spirv-val")
    if args.shader and (not args.artifact_dir or not args.slangc or not args.spirv_val):
        parser.error("--shader requiert --artifact-dir, --slangc et spirv-val")
    if args.timeout <= 0:
        parser.error("--timeout doit être positif")
    args.device = [part for key, value in zip(
        ("--device", "--vendor", "--name"), args.device or []
    ) for part in (key, value)]

    if args.corpus:
        cases = [
            (row["graph"], Path(row["command"][1]).resolve(), row["sha256"], [
                value for key, value in zip(row["command"], row["command"][1:])
                if key == "--input"
            ])
            for row in json.loads(args.corpus.read_text())["rows"] if row["mode"] == "direct"
        ]
    else:
        cases = [(args.onnx.name, args.onnx.resolve(), None, args.input)]
    if not cases:
        parser.error("Aucun graphe ONNX dans le reçu")

    args.tool_hashes = {
        "pnnx_sha256": sha256(args.pnnx),
        "audit_sha256": sha256(args.audit),
    }
    if args.shader:
        args.tool_hashes["slangc_sha256"] = sha256(args.slangc)
        args.tool_hashes["spirv_val_sha256"] = sha256(Path(args.spirv_val))
    result = {
        **args.tool_hashes,
        "precision": args.precision,
        "device": args.device,
        "rows": [],
    }
    for case in cases:
        row = audit_model(args, *case)
        print(f'{row["status"]:18} {row["graph"]}', flush=True)
        result["rows"].append(row)
    result["counts"] = dict(Counter(row["status"] for row in result["rows"]))
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    return int(any(row["status"] != "audited" for row in result["rows"]))


if __name__ == "__main__":
    sys.exit(main())
