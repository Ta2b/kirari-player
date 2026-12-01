#!/usr/bin/env python3
"""Dérive les étapes du rejeu RIFE des intervalles CUDA authentifiés."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
RIFE = HERE.parent
sys.path.insert(0, str(RIFE))
from build_replay import BUILD, replace_once, sha
from inventory import CAPTURES, UPGRADE, classify, require

INVENTORY = RIFE / "rife-425-replay-v1.json"
PRIVATE = RIFE / "build-private"
RECEIPT = RIFE / "private-build-v1.json"
ARTIFACTS = UPGRADE / "rife-motion-b2-reader-v1/profile/profil/.cache/kirari/engines/vulkan"
PIECES = ("E", "B0", "B1", "B2", "B3", "B4")
COMMON = {name: (name,) for name in ("E(A)", "E(B)", "entry", "finish", *PIECES[1:],
                                    *(f"glue{i}" for i in range(1, 5)))}
# Les fusions CUDA attestent l'ordre des opérations. Leurs implémentations Vulkan sont séparées.
LOWERING = {**COMMON, "glue3+B3": ("glue3", "B3"), "glue4+B4+finish": ("glue4", "B4", "finish")}
COLLAPSED_TRT = {"E(A)", "E(B)", *PIECES[1:]}
COLLAPSED_HYBRID = {"B0", "B1", "B2"}
MODES = ("Both", "Second", "None")
STAMPS = {
    INVENTORY: "c527bc0373fb84d935fce3e28c12dfd9c8482ff1c31afa0dff0ded0a072a6adf",
    RIFE / "inventory.py": "f6212d5632411db67110167365a576f1078f596a5868b938baef35e7cf34077b",
    CAPTURES / "receipt.json": "fb5537b00bd586cb0ce39bbad3690f9fe9e3656f423b38239ca0606fdc32a342",
    RECEIPT: "9732b98f1683a7567e776cd4284ca663c0819850c1f0c5489c07537de2f71e1c",
}


def load(path):
    return json.loads(path.read_text())


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def verified(path, digest):
    require(sha(path) == digest, f"empreinte différente : {path}")
    return path


def stages(capture):
    require(capture["first_block"] == 0, "reprise de blocs non attestée")
    route = capture["route"]
    require(route in {"trt", "hybrid"}, f"route CUDA inconnue : {route}")
    opaque = COLLAPSED_TRT if route == "trt" else COLLAPSED_HYBRID
    index = 0
    lowered = []
    mapped = []
    for row in capture["ranges"]:
        stage = row["stage"]
        require(stage in LOWERING, f"intervalle CUDA non mappé : {stage}")
        require(row["begin"] == index < row["end"] <= len(capture["launches"]), f"intervalle discontinu : {stage}")
        index = row["end"]
        mapped.append({**row, "portable_stages": LOWERING[stage], "opaque_cuda_plan": stage in opaque})
        lowered.extend(LOWERING[stage])
    require(index == len(capture["launches"]), "capture partiellement consommée")
    encode = capture["encode"]
    inputs = tuple(s for s in lowered if s.startswith("E("))
    require(encode in MODES and inputs == {"Both": ("E(A)", "E(B)"), "Second": ("E(B)",), "None": ()}[encode],
            "mode d'encodage en désaccord avec les intervalles")
    # Le cast et la copie explicite remplacent l'entrée FP32 et la rotation de vues du parent CUDA.
    if inputs:
        lowered.insert(0, "cast")
    if encode == "Second":
        lowered.insert(1, "shift(B→A)")
    return lowered, mapped


def derive(captures, recipe):
    variants = {(r["encode"], r["first_block"]): r for r in recipe["vulkan_variants"]}
    require(set(variants) == {(m, first) for m in MODES for first in (0, 2)} and
            len(recipe["vulkan_variants"]) == len(variants), "variantes de rejeu différentes")
    programs = recipe["onnx_and_vulkan"]
    require(set(programs) == set(PIECES), "morceaux Vulkan différents")
    schedules = {}
    proof = {}
    for graph_id, capture in captures.items():
        mode = capture["encode"]
        lowered, mapping = stages(capture)
        variant = variants[mode, 0]
        require(graph_id in variant["capture_ids"] and lowered == variant["stages"], f"ordre de la capture {graph_id}")
        dispatches = sum(len(programs[s.split("(")[0]]["dispatches"]) if s[0] in "EB" else int(s != "shift(B→A)")
                         for s in lowered)
        require(dispatches == variant["dispatches"] and lowered.count("shift(B→A)") == variant["copies"],
                f"nombre de dispatchs/copies de la capture {graph_id}")
        require(schedules.setdefault(mode, lowered) == lowered, f"ordre divergent dans le mode {mode}")
        proof[graph_id] = {"mode": mode, "route": capture["route"], "stages": mapping}
    for mode in MODES:
        ids = sorted(graph_id for graph_id, row in proof.items() if row["mode"] == mode)
        require(ids and ids == variants[mode, 0]["capture_ids"], f"captures manquantes pour {mode}")
        require(not variants[mode, 2]["capture_ids"], f"premier bloc 2 sans validation CUDA pour {mode}")
    return schedules, proof


def cpp_string(s):
    return json.dumps(s, ensure_ascii=True)


def emit(schedules, programs):
    code = ["// Généré à partir des intervalles de six captures CUDA vérifiées.",
            "enum class Step { Cast, Shift, EncodeA, EncodeB, Entry, Interblock, Block, Finish };",
            "struct Operation { Step step; int block = 0; };",
            "struct DispatchRecipe { std::uint32_t node; std::string_view name, shader;",
            "  std::array<std::uint32_t, 3> groups; std::uint32_t subgroup; std::size_t bindings; };", ""]
    simple = {"cast": "Cast", "shift(B→A)": "Shift", "E(A)": "EncodeA", "E(B)": "EncodeB",
              "entry": "Entry", "finish": "Finish"}
    for mode in MODES:
        code.append(f"static constexpr Operation k{mode}[] = {{")
        for stage in schedules[mode]:
            operation = simple.get(stage) or ("Interblock" if stage.startswith("glue") else "Block")
            block = f", {stage[-1]}" if operation in ("Interblock", "Block") else ""
            code.append(f"  {{Step::{operation}{block}}},")
        code.append("};")
    for piece in PIECES:
        code.append(f"static constexpr DispatchRecipe kProgram{piece}[] = {{")
        for d in programs[piece]["dispatches"]:
            loc = ", ".join(str(v) for v in d["groups"])
            code.append(f"  {{{d['node_id']}, {cpp_string(d['node'])}, {cpp_string(d['shader'])}, {{{loc}}}, "
                        f"{d['subgroup']}, {d['bindings']}}},")
        code.append("};")
    code.append("static const std::array<std::span<const DispatchRecipe>, 6> kPrograms{" +
                ", ".join(f"kProgram{p}" for p in PIECES) + "};")
    return "\n".join(code) + "\n"


def build(out, generated):
    report = load(RECEIPT)
    archive = verified(PRIVATE / "libkirari_vk_backend.a", report["archive_sha256"])
    verified(PRIVATE / "kirari_backend_vulkan.so", report["module_sha256"])
    source = verified(PRIVATE / "overlay/src/gpu/vulkan/backend/rife_fused_engine.cpp",
                      "6b346e48978798cbd9365afb62687e94de996e1e0afd6fed6cbe610ac714a561")
    guard_anchor = "ReplayEncode encode, int first_block) {\n"
    text = replace_once(source.read_text(), guard_anchor, guard_anchor + (HERE / "guards.inc").read_text() + "\n")
    begin = text.index("  DescriptorLimits limits{.sets = 7, .buffers = 34, .images = 1};")
    end = text.index("  auto ready = recorder->finish();", begin)
    text = text[:begin] + (HERE / "append.inc").read_text() + text[end:]
    revised = out / source.name
    revised.write_text(text)
    assert generated.parent == out
    obj = out / "rife_fused_engine.cpp.o"
    cc = report["commands"]["rife_fused_engine.cpp"][:]
    cc[cc.index("-c") + 1] = str(revised)
    cc[cc.index("-o") + 1] = str(obj)
    replaced = out / archive.name
    shutil.copyfile(archive, replaced)
    ar = ["ar", "r", str(replaced), str(obj)]
    module = out / "kirari_backend_vulkan.so"
    link = [str(replaced) if arg.endswith("/libkirari_vk_backend.a") else arg for arg in report["commands"]["link"]]
    link[link.index("-o") + 1] = str(module)
    commands = {"compile": cc, "archive": ar, "link": link}
    for phase, command in commands.items():
        with (out / f"{phase}.log").open("x") as log:
            subprocess.run(command, cwd=BUILD, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=120)
    (out / "exports.txt").write_text(subprocess.check_output(["nm", "-D", "--defined-only", module], text=True))
    return {"commands": commands, "files": {p.name: sha(p) for p in (revised, obj, replaced, module)}}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--build", action="store_true")
    args = cli.parse_args()
    out = args.out.resolve()
    for named, digest in STAMPS.items():
        verified(named, digest)
    recipe = load(INVENTORY)
    receipt = load(CAPTURES / "receipt.json")
    require(receipt["trace_sha256"] == recipe["capture_sha256"] and
            receipt["module_sha256"] == recipe["cuda_module_sha256"], "identité capture/recette différente")
    captures = classify(CAPTURES / "captures.ndjson", receipt)
    require({str(k): v for k, v in captures.items()} == recipe["cuda_captures"], "inventaire CUDA divergent")
    schedules, proof = derive(captures, recipe)
    programs = recipe["onnx_and_vulkan"]
    for p in programs.values():
        verified(ARTIFACTS / p["artifact"], p["artifact_sha256"])
    out.mkdir(parents=True)
    generated = out / "capture_schedule.inc"
    generated.write_text(emit(schedules, programs))
    report = {"gpu": False, "trace_sha256": recipe["capture_sha256"], "capture_nodes": sum(len(v["launches"]) for v in captures.values()),
              "captures": proof, "schedules": schedules, "warm_first_block_2": "fallback segmenté, aucune capture",
              "artifacts": {p: programs[p]["artifact_sha256"] for p in PIECES}, "generated_sha256": sha(generated)}
    dump(out / "generation.json", report)
    if args.build:
        report["build"] = build(out, generated)
        dump(out / "generation.json", report)
    print(f"Prévol CPU PASS : {len(proof)} captures, {report['capture_nodes']} noyaux, {len(schedules)} ordres")


if __name__ == "__main__":
    main()
