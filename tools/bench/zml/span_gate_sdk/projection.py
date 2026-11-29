"""Vérifie le réseau SPAN Zig complet face à la projection GEMM et au frontal de contrôle."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "span_layer"))
from pjrt_hlo import fields
from projection_region import BALANCED, NAME, replace_projection
from serie import essai_exclusif
from verifier import ids, require


def computation_digest(raw):
    """Hache la dépendance de sortie du HloModuleProto avec ses littéraux, formes et sous-calculs."""
    computations, fusions = {}, {}
    for field, payload in fields(raw):
        if field != 3:
            continue
        description = dict(fields(payload))
        nodes = {}
        for tag, row in fields(payload):
            if tag != 2:
                continue
            ins = dict(fields(row))
            op = bytes(ins[2])
            require(op != b"custom-call", "appel personnalisé inattendu dans le réseau")
            digest = sha256()
            # Les noms, métadonnées source et numéros SSA peuvent changer sans changer le calcul.
            for k, value in sorted(fields(row), key=lambda item: item[0]):
                if k in (1, 7, 35):
                    continue
                if k in (36, 37, 38):
                    dag = computations if k == 38 else nodes
                    value = b"".join(dag[i] for i in ids(value))
                elif isinstance(value, int):
                    value = struct.pack("<Q", value)
                digest.update(struct.pack("<IQ", k, len(value)))
                digest.update(value)
            fingerprint = digest.digest()
            nodes[ins.get(35, 0)] = fingerprint
            if op == b"fusion":
                name = bytes(ins[1]).decode().split(".")[0]
                require(name not in fusions and ins[11] == b"kCustom" and 43 not in ins, name)
                fusions[name] = fingerprint.hex()
        computations[description.get(5, 0)] = nodes[description.get(6, 0)]
    module = dict(fields(raw))
    return bytes(module[1]).decode(), computations[module[6]].hex(), fusions


def inspect(text):
    from jaxlib import _jax
    return computation_digest(_jax.mlir.mlir_module_to_xla_computation(text, False, False).as_serialized_hlo_module_proto())


def invoke(tool, weights, output, options, fail=False, size=(1080, 1920)):
    output.unlink(missing_ok=True)
    call = subprocess.run([tool, weights, *map(str, size), output, *options], capture_output=True)
    if fail:
        require(call.returncode and not output.exists(), f"option acceptée à tort : {options}")
        return
    require(call.returncode == 0, f"{options} : {call.stderr.decode()}")


def standard(reference, frontend, weights, family, directory):
    old, new = directory / "ancien.mlir", directory / "nouveau.mlir"
    modes = ["", "--attention-dot", f"--span-{family}-portable-gates", f"--span-{family}-triton-gates"]
    projections = ["", "--projection-dot", "--projection-strips", "--projection-pixel-strips", "--projection-gate-strips"]
    hashes = {}
    for mode in modes:
        for projection in projections:
            if "gates" in mode and projection == "--projection-gate-strips":
                continue
            opts = [s for s in (mode, projection) if s]
            invoke(reference, weights, old, opts)
            invoke(frontend, weights, new, opts)
            require(old.read_bytes() == new.read_bytes(), str(opts))
            hashes[" ".join(opts) or "standard"] = sha256(old.read_bytes()).hexdigest()
    return hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("frontal", "temoin", "balanced", "performance", "rapport"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    gates = "--span-balanced-triton-gates"
    projection = "--span-balanced-triton-projection"
    with essai_exclusif(), tempfile.TemporaryDirectory() as work:
        directory = Path(work)
        source, candidate = directory / "bandes.mlir", directory / "projection.mlir"
        invoke(args.temoin, args.balanced, source, [gates, "--projection-strips"])
        invoke(args.frontal, args.balanced, candidate, [gates, projection])
        python_text = replace_projection(source.read_text())
        ref_module, ref_digest, ref_fusions = inspect(python_text)
        candidate_text = candidate.read_text()
        module, digest, fusions = inspect(candidate_text)
        require(ref_module == "kirari_span_balanced_gate8" and module == ref_module + "_projection", module)
        require(fusions == ref_fusions and set(fusions) == {NAME, *(BALANCED.name(n) for n in range(1, 9))},
                "fusion incorrecte")
        require(ref_digest == digest and "stablehlo.while(" not in candidate_text, "réseau incorrect")
        report = {"module": module, "hlo_calcul": digest, "regions": fusions,
                  "point_de_controle": {"mlir_python": sha256(python_text.encode()).hexdigest(),
                                        "mlir_zig": sha256(candidate.read_bytes()).hexdigest()},
                  "sha256_frontal": sha256(args.frontal.read_bytes()).hexdigest(),
                  "sha256_temoin": sha256(args.temoin.read_bytes()).hexdigest(), "standard": {}}
        for family in ("balanced", "performance"):
            report["standard"][family] = standard(args.temoin, args.frontal, getattr(args, family), family, directory)
        for option in ("--projection-dot", "--projection-strips", "--projection-pixel-strips", "--projection-gate-strips"):
            invoke(args.frontal, args.balanced, candidate, [projection, gates, option], fail=True)
        for options, weights, size in [
            ([projection], args.balanced, (1080, 1920)),
            ([projection, "--span-balanced-portable-gates"], args.balanced, (1080, 1920)),
            ([projection, "--span-performance-triton-gates"], args.performance, (1080, 1920)),
            ([projection, gates], args.balanced, (720, 1280)),
        ]:
            invoke(args.frontal, weights, candidate, options, fail=True, size=size)
    args.rapport.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(module, digest, len(fusions), {k: len(v) for k, v in report["standard"].items()})


if __name__ == "__main__":
    main()
