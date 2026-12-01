"""Construit en privé les deux patches de chronométrage Vulkan, à partir d'un build complet."""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PATCHES = (HERE / "vulkan-stage-after-waits.patch", HERE / "vulkan-stage-shared-timeline.patch")
BACKEND = Path("src/gpu/vulkan/backend")
COMPUTE = Path("src/gpu/vulkan/compute")
TEST = Path("tests/unit/vk_backend/stage_clock_test.cpp")
ADAPTED = {TEST, *(BACKEND / name for name in (
    "queue.cpp", "kernel_ops.cpp", "kernel_frames.cpp", "stage_clock.cpp", "vulkan_backend.cpp",
    "shared_models/span_slang.cpp", "shared_models/rife_ncnn.cpp", "shared_models/shared_models.cpp")),
    *(COMPUTE / name for name in ("queue.cpp", "context.cpp", "context_create.cpp"))}
LIBRARIES = (BACKEND / "libkirari_vk_backend.a", COMPUTE / "libkirari_vk_compute.a")
TARGETS = ("kirari_vk_backend_tests", "kirari_backend_vulkan")


def run(argv, log, cwd):
    with log.open("w") as stream:
        print(shlex.join(list(map(str, argv))), file=stream, flush=True)
        result = subprocess.run(argv, cwd=cwd, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"Commande refusée ({result.returncode}), voir {log}")


def stage_sources(overlay):
    modified = {Path(line.removeprefix("+++ b/")) for patch in PATCHES
                for line in patch.read_text().splitlines() if line.startswith("+++ b/")}
    for rel in modified | ADAPTED:
        path = overlay / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / rel, path)
    # Un overlay sous build/ ne doit pas découvrir le dépôt parent. Sinon git apply
    # ignore les chemins hors du préfixe courant tout en rendant un succès.
    env = {**os.environ, "GIT_CEILING_DIRECTORIES": str(overlay.parent)}
    for patch in PATCHES:
        files = [overlay / line.removeprefix("+++ b/") for line in patch.read_text().splitlines()
                 if line.startswith("+++ b/")]
        original = {file: file.read_bytes() for file in files}
        subprocess.run(["git", "apply", "--check", patch], cwd=overlay, env=env, check=True)
        subprocess.run(["git", "apply", patch], cwd=overlay, env=env, check=True)
        if unchanged := [file for file, data in original.items() if file.read_bytes() == data]:
            raise RuntimeError(f"Le patch {patch.name} a laissé des sources intactes : {unchanged}")


def entries(build):
    compiled = json.loads((build / "compile_commands.json").read_text())
    for item in compiled:
        try:
            yield Path(item["file"]).relative_to(REPO), item
        except ValueError:
            continue


def compile_all(build, out, overlay, tests_only, plugin_only=False, sources=ADAPTED):
    rows = [(path, row) for path, row in entries(build) if path in sources]
    if (missing := sources - {path for path, _ in rows}):
        raise ValueError(f"Build sans TU nécessaires : {missing}")

    def compile_one(item):
        rel, entry = item
        args = shlex.split(entry["command"])
        args[1:1] = ["-I" + str(overlay / "src"), "-iquote" + str(REPO / rel.parent)]
        args[args.index("-c") + 1] = str(overlay / rel)
        output_index = args.index("-o") + 1
        key = Path(args[output_index])
        if key.is_absolute():
            key = key.relative_to(build)
        plugin_member = "kirari_backend_vulkan.dir" in key.parts
        if (tests_only and plugin_member) or (plugin_only and not plugin_member):
            return None
        output = out / "objects" / key
        output.parent.mkdir(parents=True, exist_ok=True)
        args[output_index] = str(output)
        run(args, output.with_suffix(".compile.log"), entry["directory"])
        return key, output

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        return dict(result for result in pool.map(compile_one, rows) if result is not None)


def clone_archives(build, out, compiled):
    archives = {}
    for original in LIBRARIES:
        target = out / original.name
        shutil.copyfile(build / original, target)
        key = original.stem.removeprefix("lib")
        members = [p for rel, p in compiled.items() if f"{key}.dir" in rel.parts]
        if not members:
            raise ValueError(f"Aucun membre adapté pour {original}")
        existing = subprocess.check_output(["gcc-ar", "t", target], text=True).splitlines()
        if any(existing.count(member.name) != 1 for member in members):
            raise ValueError(f"Membre d'origine ambigu pour {original}")
        run(["gcc-ar", "rcs", target, *members], out / (target.name + ".log"), build)
        archives[original] = target
    return archives


def link(build, out, overrides, target):
    commands = subprocess.check_output(["ninja", "-t", "commands", target], cwd=build, text=True)
    args = shlex.split(commands.splitlines()[-1])
    if args[:2] != [":", "&&"] or args[-2:] != ["&&", ":"] or "&&" in args[2:-2]:
        raise ValueError(f"Recette de lien imprévue pour {target}")
    args = [a for a in args[2:-2] if not a.startswith("-Wl,--dependency-file=")]
    args = [str(overrides.get(Path(a), a)) for a in args]
    index = args.index("-o") + 1
    binary = out / Path(args[index]).name
    args[index] = str(binary)
    run(args, out / (binary.name + ".link.log"), build)
    return binary


def verified_inventory(listing):
    return "5 matching test cases" in listing and "[shared_timeline]" in listing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("out", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--tests-only", action="store_true")
    mode.add_argument("--plugin-after-tests", action="store_true")
    args = parser.parse_args()
    build, out = args.build.resolve(), args.out.resolve()
    overlay = out / "overlay"
    if args.plugin_after_tests:
        if not verified_inventory((out / "stage-clock.inventory.txt").read_text()):
            raise RuntimeError("Tests instrumentés absents ou inventaire incomplet")
        archives = {original: out / original.name for original in LIBRARIES}
        if (out / "kirari_backend_vulkan.so").exists() or not all(path.is_file() for path in archives.values()):
            raise RuntimeError("Sortie module déjà occupée ou archives privées absentes")
        objects = compile_all(build, out, overlay, tests_only=False, plugin_only=True)
        targets = TARGETS[1:]
    else:
        out.mkdir(parents=True)
        stage_sources(overlay)
        objects = compile_all(build, out, overlay, args.tests_only)
        archives = clone_archives(build, out, objects)
        targets = TARGETS[:1] if args.tests_only else TARGETS
    for target in targets:
        binary = link(build, out, {**objects, **archives}, target)
        if target == "kirari_vk_backend_tests":
            result = out / "stage-clock.inventory.txt"
            run([binary, "--list-tests", "[stage_clock]"], result, build)
            if not verified_inventory(result.read_text()):
                raise RuntimeError(f"Inventaire des tests instrumentés incomplet : {result}")
        print(binary, flush=True)


if __name__ == "__main__":
    main()
