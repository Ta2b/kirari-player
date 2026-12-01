#!/usr/bin/env python3
"""Construit la sonde privée avec les drapeaux et bibliothèques du lecteur déjà compilé."""

import argparse
import json
from pathlib import Path
import shlex
import subprocess


HERE = Path(__file__).resolve().parent
MAIN_OBJECT = "src/app/CMakeFiles/kirari.dir/main.cpp.o"
TARGET = "src/app/kirari"


def compile_flags(build):
    rows = json.loads((build / "compile_commands.json").read_text())
    row, = (r for r in rows if r["file"].endswith("/src/app/play/placebo_screen.cpp"))
    command = shlex.split(row["command"])
    split = command.index("-o")
    if command[split + 2:] != ["-c", row["file"]]:
        raise RuntimeError("commande de compilation du lecteur différente")
    return command[:split], Path(row["directory"])


def link(build, out, objects, extra):
    raw = subprocess.check_output(["ninja", "-t", "commands", "-s", TARGET], cwd=build, text=True)
    argv = shlex.split(raw)
    if argv[:2] != [":", "&&"] or argv[-2:] != ["&&", ":"]:
        raise RuntimeError("commande de liaison Ninja différente")
    argv = [arg for arg in argv[2:-2] if not arg.startswith("-Wl,--dependency-file=")]
    source = argv.index(MAIN_OBJECT)
    argv[source:source + 1] = [str(path) for path in objects]
    target = argv.index("-o") + 1
    if argv[target] != TARGET:
        raise RuntimeError("cible de liaison de Kirari différente")
    argv[target] = str(out)
    compute = "src/gpu/vulkan/compute/libkirari_vk_compute.a"
    if compute not in argv:
        argv.insert(argv.index("src/app/libkirari_app.a") + 1, compute)
    argv += extra
    out.with_suffix(".link.json").write_text(json.dumps({"cwd": str(build), "argv": argv}, indent=2) + "\n")
    subprocess.run(argv, cwd=build, check=True)


def prepare(build, output, entry, additions, extra_link):
    output.mkdir(parents=True, exist_ok=True)
    flags, cwd = compile_flags(build)

    def compile_source(name):
        source = HERE / f"{name}.cpp"
        obj = output / f"{name}.o"
        subprocess.run([*flags, "-o", str(obj), "-c", str(source)], cwd=cwd, check=True)
        return obj

    helper = compile_source("production_screen")
    if entry is None:
        entry = compile_source("smoke")
        name = "screen_smoke"
    else:
        entry = entry.resolve(strict=True)
        name = "motion_replay_wayland"
    executable = output / name
    link(build, executable, [entry, helper, *[path.resolve(strict=True) for path in additions]], extra_link)
    if name == "screen_smoke":
        subprocess.run([executable, "--cpu-self-test"], check=True)
    print(executable)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--entry-object", type=Path)
    parser.add_argument("--extra-object", type=Path, action="append", default=[])
    parser.add_argument("--extra-link", action="append", default=[])
    args = parser.parse_args()
    prepare(args.build.resolve(strict=True), args.out.resolve(), args.entry_object,
            args.extra_object, args.extra_link)
