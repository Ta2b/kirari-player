#!/usr/bin/env python3
"""Assemble les recettes Vulkan Kirari à partir des captures et des sources NVIDIA."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from convert_span_capture import FIXTURE, SOURCE, convert, digest, replay, require

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BAKE = ROOT / "build/kirari-bake"
RIFE_VERIFY = HERE / "rife-capture-bridge/verify.py"
RIFE_PACKAGES = BAKE / "rife-capture-bridge-v1"
RIFE_GENERATION = SOURCE.parent / "kirari-convert-v1/rife/generation.json"
WARP_SOURCE = HERE.parent / "graph-recipe-probe"
WARP = HERE / "cuda-warp"
CUDA = ROOT / "src/gpu/cuda/backend"

# Le périmètre suit les appels du backend NVIDIA, y compris les opérations hors CUDA Graph.
SOURCE_STAGES = {
    "ingest": ("tensorrt_kernels.cpp",),
    "temporalfix": ("tensorrt_tfix_fused.cpp", "tfix_fused_native.cpp"),
    "span": ("tensorrt_span_fp8.cpp", "span_fp8_engine.cpp", "span_fp8_tiles.cpp"),
    "rife": ("tensorrt_rife_fused.cpp", "rife_fused_kernels.cu"),
    "distildrba": ("tensorrt_drba_fused.cpp", "drba_fused_kernels.cu"),
    "gmfss": ("tensorrt_gmfss_fused.cpp", "tensorrt_gmfss_pair.cpp"),
    "warp": ("tensorrt_warp.cpp", "warp_kernels.cu"),
    "grade": ("tensorrt_stats.cpp", "tensorrt_kernels.cpp"),
    "ring": ("tensorrt_kernels.cpp", "tensorrt_lanes.cpp"),
    "export": ("tensorrt_export.cpp", "export_kernels.cu"),
}
PENDING = {
    "ingest": "Raccorder les surfaces NV12/P010, la couleur et le décodage au périphérique du lecteur",
    "temporalfix": "Porter les scans, les warps et la réutilisation de la fenêtre complète",
    "span": "Raccorder les autres profils SPAN et les écritures directes dans le ring",
    "rife": "Porter les colles CUDA, le flot/masque, les conversions FP16 et les transitions de cache",
    "distildrba": "Associer les partitions TensorRT et porter les colles spécialisées",
    "gmfss": "Associer les branches GMFlow/GridNet et porter les projections et fusions",
    "warp": "Qualifier les variantes CUDA fusionnées et les contrats de flow et de masque",
    "grade": "Porter les étapes et la colorimétrie sur les ressources Vulkan du lecteur",
    "ring": "Relier les attentes de décodage, les valeurs timeline et la présentation",
    "export": "Vérifier le chemin des images produites vers l'encodeur",
}


def dump(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def copy_checked(source, dest, files):
    dest.mkdir(parents=True)
    for name, want in files.items():
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, target)
        require(digest(target) == want, f"Empreinte invalide dans le paquet exporté : {name}")


def add_warp(staging, temporary, slangc, runner):
    dest = staging / "warp-bilinear"
    dest.mkdir()
    recipe = WARP_SOURCE / "warp-recipe.json"
    capture = SOURCE.parent / "capture.json"
    symbols = WARP_SOURCE / "warp-symbols-sm89.json"
    generated = dest / "dispatches.inc"
    subprocess.run([sys.executable, "-B", WARP / "prepare.py", "--recipe", recipe, "--capture", capture,
                    "--symbols", symbols, "--output", generated], check=True, timeout=30)
    subprocess.run(["bash", WARP / "compile_shader.sh", slangc, temporary],
                   check=True, timeout=45)
    shader = dest / "warp_blend.spv"
    shutil.copyfile(temporary / shader.name, shader)
    result = {
        "source_capture_sha256": digest(capture),
        "source_recipe_sha256": digest(recipe),
        "source_shader_sha256": digest(WARP / "warp_blend.slang"),
        "files": {path.name: digest(path) for path in (generated, shader)},
        "edge": json.loads(capture.read_text())["edges"][0],
        "target": "Slang Vulkan, stockage FP16, calcul FP32 et arrondi final RTE",
        "scope": "warp_blend<false,false>, t=0,5, sans pan, pose ni surface",
    }
    if runner:
        log = subprocess.check_output([runner, shader, "--borrowed"], text=True, timeout=45)
        require(all(phrase in log for phrase in ("cuda_edge=0->1", "dispatches_par_rejeu=2",
                                                 "valeurs_par_sortie=1581", "oracle_bit_exact=1",
                                                 "gardes_intactes=1", "device=borrowed_kirari_vkdevice",
                                                 "file_kirari_valide_apres_arret_ncnn=1")),
                "La preuve GPU du rejeu du warp CUDA ne suit pas le contrat")
        result["execution"] = {"runner_sha256": digest(runner), "receipt": log}
    dump(dest / "recipe.json", result)
    return result


def attach_rife_proofs(recipe, directory):
    result = {}
    for stage, record in recipe["ncnn_partition_candidates"].items():
        path = directory / f"gpu-{stage}-4070ti.json"
        report = json.loads(path.read_text())
        runtime = report["runtime"]
        require(report["pass"] and report["outside_tolerance"] == 0 and runtime["precision"] == "fp32"
                and runtime["cpu_fallback"] is False
                and runtime["model_sha256"] == record["files"]["model.param"]
                and runtime["weights_sha256"] == record["files"]["model.bin"],
                f"Le reçu GPU ne correspond pas à la partition {stage}")
        result[stage] = {"receipt_sha256": digest(path), "max_abs": report["max_abs"], "device": runtime["device"]}
    recipe["partition_gpu_proofs"] = result


def assemble(out, span_package, rife_packages, trace, span_runner, slangc, warp_runner, rife_proofs):
    require(not out.exists() and out.parent.is_dir(), "Le dossier de sortie doit être neuf")
    trace_sha = digest(trace)
    traces = [json.loads(line) for line in trace.read_text().splitlines()]
    gpu_graphs = {str(row["id"]): len(row["nodes"]) for row in traces}
    require(len(gpu_graphs) == len(traces), "Identifiant de capture CUDA dupliqué")
    span = convert(span_package, FIXTURE, SOURCE / "span-c64-vertical-recipe.json", trace)
    rife = json.loads(subprocess.check_output(
        [sys.executable, "-B", RIFE_VERIFY, "--generation", RIFE_GENERATION, "--partitions", rife_packages],
        text=True, timeout=60,
    ))
    require(rife["capture"]["trace_sha256"] == span["cuda"]["trace_sha256"] == trace_sha,
            "Les recettes ne proviennent pas de la même capture")
    if rife_proofs:
        attach_rife_proofs(rife, rife_proofs)
    span_id = str(span["cuda"]["graph"])
    covered = {span_id, *span["cuda"]["same_recipe_captures"], *rife["capture"]["captures"]}
    require(covered <= set(gpu_graphs) and len(span["cuda"]["nodes"]) == gpu_graphs[span_id],
            "Inventaire des variantes CUDA différent")
    with tempfile.TemporaryDirectory(prefix=".kirari-vulkan-", dir=out.parent) as temp:
        staging = Path(temp) / "bundle"
        span_files = {"manifest.json": span["target"]["package_manifest_sha256"], **span["target"]["files"]}
        span_dest = staging / "span-balanced"
        copy_checked(span_package, span_dest, span_files)
        if span_runner:
            span["execution"] = replay(span, span_dest, FIXTURE, span_runner)
        dump(span_dest / "recipe.json", span)
        warp = add_warp(staging, Path(temp) / "warp-compile", slangc, warp_runner)
        rife_dest = staging / "rife-motion-425"
        for stage, record in rife["ncnn_partition_candidates"].items():
            folder = "encode" if stage == "E" else f"bloc{stage[1:]}"
            copy_checked(rife_packages / folder, rife_dest / folder, {
                "manifest.json": record["package_manifest_sha256"], **record["files"],
            })
        dump(rife_dest / "recipe.json", rife)
        states = {}
        for stage, files in SOURCE_STAGES.items():
            states[stage] = {
                "source": {name: digest(CUDA / name) for name in files},
                "remaining": PENDING[stage],
            }
        states["span"]["converted_profile"] = "span-balanced/recipe.json"
        states["span"]["qualification"] = ("gpu_pass" if span.get("execution", {}).get("parity", {}).get("pass")
                                            else "generated")
        states["rife"]["candidate_recipes"] = "rife-motion-425/recipe.json"
        states["rife"]["qualification"] = "partitions_gpu_pass" if rife_proofs else "partition_boundaries"
        states["warp"]["converted_profile"] = "warp-bilinear/recipe.json"
        states["warp"]["qualification"] = "gpu_pass" if "execution" in warp else "generated"
        unbound = sorted(set(gpu_graphs) - covered, key=int)
        incomplete = unbound or any(stage["remaining"] for stage in states.values())
        inventory = {
            "schema": 1,
            "backend": "Vulkan Slang et NCNN",
            "status": "incomplete" if incomplete else "complete",
            "source_capture": {"sha256": trace_sha, "graphs": gpu_graphs,
                               "unbound": unbound},
            "stages": states,
        }
        dump(staging / "conversion.json", inventory)
        staging.rename(out)
    return inventory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--capture", type=Path, default=SOURCE / "captures.ndjson")
    parser.add_argument("--span-package", type=Path, default=BAKE / "artifacts/span-balanced-captured1080")
    parser.add_argument("--rife-packages", type=Path, default=RIFE_PACKAGES)
    parser.add_argument("--rife-proofs", type=Path, help="Reçus de qualification des six partitions RIFE")
    parser.add_argument("--slangc", type=Path, default=ROOT / "build/rd-slang/usr/bin/slangc")
    parser.add_argument("--replay-span", type=Path, help="Qualifier SPAN avec le VkDevice Kirari sous le verrou GPU")
    parser.add_argument("--replay-warp", type=Path, help="Qualifier le warp avec le VkDevice Kirari sous le verrou GPU")
    args = parser.parse_args()
    result = assemble(args.out, args.span_package, args.rife_packages, args.capture, args.replay_span,
                      args.slangc, args.replay_warp, args.rife_proofs)
    print(f"Conversion partielle : {args.out / 'conversion.json'} ; {len(result['stages'])} étapes inventoriées")
    return int(result["status"] != "complete")


if __name__ == "__main__":
    raise SystemExit(main())
