"""Essai de codegen Vulkan scalaire/vectoriel : retire uniquement les capacités MMA du target WGP.

Le graphe Torch importé et toutes les opérations/constantes restent inchangés. Deux intermédiaires
MLIR sont conservés en mémoire et authentifiés, avant reprise officielle du pipeline IREE.
"""
import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess

from graphs import HERE, sha
from run_iree import NATIVE, result, unpack

MMA = re.compile(rb"mma = \[(?:<[^<>]+>(?:, )?)+\]")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def run(stage, flags, log, input_bytes=None):
    cmd = [str(v) for v in flags]
    with log.open("xb") as stream:
        stream.write((shlex.join(cmd) + "\n").encode())
        stream.flush()
        try:
            p = subprocess.run(cmd, input=input_bytes, stdout=subprocess.PIPE, stderr=stream,
                               timeout=90, check=False)
            return p.returncode, p.stdout
        except subprocess.TimeoutExpired:
            stream.write(f"Délai dépassé à l'étape {stage}\n".encode())
            return 124, b""


def remove_mma_capabilities(data):
    matches = list(MMA.finditer(data))
    if not matches or any(b"#iree_gpu.target<" not in data[data.rfind(b"\n", 0, m.start()) + 1:m.start()]
                          for m in matches):
        raise ValueError("Liste de MMA non située dans les attributs cibles attendus")
    if b"compute = fp64|fp32|fp16" not in data and b"compute = fp32|fp16" not in data:
        raise ValueError("Capacité d'arithmétique FP16 attendue")
    modified = MMA.sub(b"mma = []", data)
    if MMA.search(modified) or modified.count(b"mma = []") != len(matches):
        raise ValueError("Les listes MMA n'ont pas disparu")
    # Reconstruction octet par octet : pas d'autre modification dans la représentation intermédiaire.
    marker = re.compile(rb"mma = \[\]")
    entries = iter(m.group(0) for m in matches)
    if marker.sub(lambda _: next(entries), modified) != data:
        raise ValueError("Modification inattendue du module intermédiaire")
    return modified, len(matches), sorted({m.group(0).decode() for m in matches})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("graphs", nargs="+", choices=["temporalfix", "span"])
    p.add_argument("--target", choices=["ada", "rdna3"], default="ada")
    args = p.parse_args()
    out = HERE / "artifacts"
    dest = out / "variants"
    dest.mkdir(exist_ok=True)
    facts = json.loads((out / "iree-compilation.json").read_text())
    prefix = HERE / ".tools" / "unpacked"
    native = unpack("compiler", prefix)
    fail = False
    try:
        compiler = prefix / NATIVE / "iree-compile"
        flags = [compiler, "--iree-hal-target-device=vulkan", f"--iree-vulkan-target={args.target}",
                 "--iree-vulkan-dispatch-abi=descriptors", "--iree-opt-numeric-precision-reduction=false"]
        for name in args.graphs:
            f = facts[name]
            mlir = out / f["import"]["artifact"]
            if sha(mlir) != f["import"]["sha256"]:
                raise ValueError("Entrée Torch MLIR altérée")
            if any(v["type"] != "FLOAT16" for v in f["inputs"] + f["outputs"]):
                raise ValueError("ABI modifiée")
            stem = f"{name}-{args.target}-no-mma-target"
            report = dest / (stem + ".json")
            vmfb = dest / (stem + ".vmfb")
            info = {"graph": name, "target": args.target, "source_sha256": f["sha256_source"],
                    "torch_mlir_sha256": sha(mlir), "inputs": f["inputs"], "outputs": f["outputs"],
                    "method": "remove target WGP mma capability list only; keep compute/storage FP16 and all other bytes",
                    "execution": "not-run"}
            try:
                log = dest / (stem + "-sources.log")
                rc, source = run("sources", [*flags, "--compile-to=executable-sources", mlir, "-o", "-"], log)
                info["executable_sources"] = {"returncode": rc, "sha256": digest(source), "bytes": len(source)}
                if rc != 0:
                    raise RuntimeError("Génération des sources HAL échouée")
                modified, count, removed = remove_mma_capabilities(source)
                info["modified_executable_sources"] = {"sha256": digest(modified), "removed_lists": count,
                                                       "removed_mma_types": removed}
                log = dest / (stem + "-config.log")
                rc, config = run("config", [*flags, "--compile-from=executable-sources",
                    "--compile-to=executable-configurations", "-", "-o", "-"], log, modified)
                info["executable_configurations"] = {"returncode": rc, "sha256": digest(config), "bytes": len(config)}
                if rc:
                    raise RuntimeError("Configuration sans MMA échouée")
                info["executable_configurations"]["translation_pipelines"] = sorted(set(
                    x.decode() for x in re.findall(rb"#iree_codegen\.translation_info<[^>\n]+", config)))
                log = dest / (stem + "-compile.log")
                rc, _ = run("compile", [*flags, "--compile-from=executable-configurations", "-", "-o", vmfb], log, config)
                info["compile"] = result(rc, log, vmfb)
                fail |= rc != 0
            except Exception as error:
                info["error"] = f"{type(error).__name__}: {error}"
                fail = True
            with report.open("x") as file:
                file.write(json.dumps(info, indent=2) + "\n")
            print(name, info.get("compile", info.get("error")), flush=True)
    finally:
        os.close(native)
        (prefix / NATIVE / "libIREECompiler.so").unlink(missing_ok=True)
    return int(fail)


if __name__ == "__main__":
    raise SystemExit(main())
