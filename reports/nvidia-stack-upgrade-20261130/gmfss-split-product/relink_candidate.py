#!/usr/bin/env python3
"""Compilation CPU ciblée du candidat flow-f32, sans toucher au checkout/build RC11."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shlex
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
UP = ROOT / "build/chantier-nvidia/upgrade-11.5-20261130"
BASE = UP / "rc115-stack-only-candidate"
BUILD = UP / "build"
OVERLAY = HERE / "candidate"
OUT = UP / "gmfss-flow-product-relink"
CERT = OVERLAY / "src/gpu/cuda/backend/gmfss_split_bounds.h"
ORACLE = HERE / "oracle-sparse-v1/oracle.deflate"
PREP = "src/prepare/libkirari_prepare.a"
APP = "src/app/libkirari_app.a"
MODULE = "src/gpu/cuda/backend/kirari_backend_tensorrt.so"
PLAYER = "src/app/kirari"
TEST = "tests/unit/prepare/kirari_prepare_tests"


def ninja(*args):
    return subprocess.check_output(["ninja", "-C", str(BUILD), "-t", *args], text=True)


def output_of(args):
    return args[args.index("-o") + 1]


def command_map():
    commands = json.loads((BUILD / "compile_commands.json").read_text())
    return {output_of(shlex.split(c["command"])): c for c in commands
            if "-o" in shlex.split(c["command"])}


def affected(commands):
    headers = {str(p.relative_to(OVERLAY)) for p in OVERLAY.rglob("*.h")
               if (BASE / p.relative_to(OVERLAY)).is_file()}
    changed = {str(p.relative_to(OVERLAY)) for p in OVERLAY.rglob("*.cpp")}
    keys = set()
    object_file = ""
    for line in ninja("deps").splitlines():
        if line and not line.startswith(" "):
            object_file = line.split(":")[0]
        elif object_file in commands and any(line.strip().endswith("/" + h) for h in headers):
            keys.add(object_file)
    for key, command in commands.items():
        source = Path(command["file"])
        if any(str(source).endswith("/" + rel) for rel in changed):
            keys.add(key)
    prefixes = ("src/prepare/", "src/gpu/cuda/backend/", "src/app/", "tests/unit/prepare/")
    return sorted(k for k in keys if k.startswith(prefixes))


def compile_one(obj, rel, command):
    args = shlex.split(command["command"])
    dest = OUT / obj
    dest.parent.mkdir(parents=True, exist_ok=True)
    args[args.index("-o") + 1] = str(dest)
    source = OVERLAY / rel if (OVERLAY / rel).is_file() else BASE / rel
    args[args.index("-c") + 1] = str(source)
    args[1:1] = ["-I" + str(OVERLAY / "src"), "-I" + str(BASE / "src"), "-Werror"]
    if rel.startswith("tests/"):
        args[1:1] = ["-I" + str(BASE / Path(rel).parent)]
    if rel.endswith("gmfss_split_guard.cpp"):
        args[1:1] = [f'-DKIRARI_GMFSS_SPLIT_ORACLE_PATH="{ORACLE}"',
                     f'-DKIRARI_GMFSS_SPLIT_BOUNDS_HEADER="{CERT}"']
    log = subprocess.run(args, cwd=BUILD, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(str(rel), log.returncode, log.stdout, flush=True)
    if log.returncode:
        raise RuntimeError(f"compilation : {rel}")
    return obj


def linker(target):
    command = ninja("commands", target).splitlines()[-1]
    toks = shlex.split(command)
    if target.endswith(".a"):
        start = toks.index("/usr/bin/ar")
        end = toks.index("&&", start)
        result = toks[start:end]
        result[2] = str(OUT / target)
        return result
    start = toks.index("/usr/bin/c++")
    end = toks.index("&&", start)
    result = toks[start:end]
    result[result.index("-o") + 1] = str(OUT / target)
    for i, arg in enumerate(result):
        if arg.startswith("-Wl,--dependency-file="):
            result[i] = "-Wl,--dependency-file=" + str(OUT / target) + ".link.d"
    return result


def link(target, replacements, new=()):
    dest = OUT / target
    dest.parent.mkdir(parents=True, exist_ok=True)
    args = [str(OUT / a) if a in replacements else a for a in linker(target)]
    if new:
        index = max(i for i, a in enumerate(args) if a.endswith(".o")) + 1
        args[index:index] = [str(OUT / p) for p in new]
    print("link", target, flush=True)
    subprocess.run(args, cwd=BUILD, check=True)
    if target.endswith(".a"):
        subprocess.run(["/usr/bin/ranlib", str(dest)], check=True)
    replacements.add(target)


def main():
    if OUT.exists() and any(OUT.iterdir()):
        raise RuntimeError(f"répertoire de relink déjà utilisé : {OUT}")
    OUT.mkdir(exist_ok=True)
    jobs = min(3, int(sys.argv[1])) if len(sys.argv) > 1 else 2
    commands = command_map()
    keys = affected(commands)
    work = []
    for obj in keys:
        c = commands[obj]
        rel = Path(c["file"]).relative_to(UP / "src")
        work.append((obj, str(rel), c))
    extra = []
    for exemplar, target in (
        ("src/prepare/gmfss_fused.cpp", "src/prepare/gmfss_flow_precision.cpp"),
        ("src/gpu/cuda/backend/gmfss_fused_engine.cpp", "src/gpu/cuda/backend/gmfss_split_guard.cpp"),
    ):
        obj, source, c = next(item for item in work if item[1] == exemplar)
        obj = obj.replace(Path(exemplar).name, Path(target).name)
        work.append((obj, target, c))
        extra.append(obj)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        results = list(pool.map(lambda task: compile_one(*task), work))
    replacements = set(results)
    link(PREP, replacements, [extra[0]])
    link(APP, replacements)
    link(MODULE, replacements, [extra[1]])
    link(PLAYER, replacements)
    link(TEST, replacements)
    # Les deux seuls artefacts d'exploitation locaux sont l'exécutable et le module.
    app = OUT / PLAYER
    (app.parent / "kirari_backend_tensorrt.so").symlink_to(OUT / MODULE)
    (app.parent / "kirari_backend_vulkan.so").symlink_to(
        BUILD / "src/gpu/vulkan/backend/kirari_backend_vulkan.so")
    print("Relink CPU candidat terminé :", app, flush=True)


if __name__ == "__main__":
    main()
