#!/usr/bin/env python3
"""Relie le prototype asynchrone sans modifier le SDK NCNN d'adoption installé."""

import argparse
from pathlib import Path
import shlex
import shutil
import subprocess


VERSIONED_LIBRARY = "libncnn.so.1.0.20261020"


def command(build, target):
    result = subprocess.run(["ninja", "-C", str(build), "-t", "commands", target],
                            check=True, capture_output=True, text=True)
    return shlex.split(result.stdout.splitlines()[-1])


def replace_argument(args, flag, value):
    args[args.index(flag) + 1] = str(value)


def relink(source, build, output, patch):
    private_source = output / "source"
    local_src = private_source / "src"
    local_src.mkdir(parents=True)
    for name in ("command.cpp", "command.h", "gpu.cpp", "gpu.h"):
        shutil.copyfile(source / "src" / name, local_src / name)
    with patch.open() as diff:
        subprocess.run(["patch", "-p1", "--fuzz=0"], cwd=private_source, stdin=diff, check=True)

    link = command(build, f"src/{VERSIONED_LIBRARY}")
    if link[:2] != [":", "&&"] or link[-2:] != ["&&", ":"]:
        raise RuntimeError("commande de lien Ninja inattendue")
    link = link[2:-2]
    for unit in ("command", "gpu"):
        target = f"src/CMakeFiles/ncnn.dir/{unit}.cpp.o"
        compile_unit = command(build, target)
        if Path(compile_unit[compile_unit.index("-c") + 1]).resolve() != source / "src" / f"{unit}.cpp":
            raise RuntimeError("l'arbre source ne correspond pas au build Ninja")
        obj = output / f"{unit}.cpp.o"
        replace_argument(compile_unit, "-c", local_src / f"{unit}.cpp")
        replace_argument(compile_unit, "-o", obj)
        replace_argument(compile_unit, "-MT", obj)
        replace_argument(compile_unit, "-MF", obj.with_suffix(".o.d"))
        subprocess.run(compile_unit, cwd=build, check=True)
        link[link.index(target)] = str(obj)
    replace_argument(link, "-o", output / VERSIONED_LIBRARY)
    subprocess.run(link, cwd=build, check=True)
    for name in ("libncnn.so", "libncnn.so.1"):
        (output / name).symlink_to(VERSIONED_LIBRARY)
    local_include = output / "include" / "ncnn"
    local_include.mkdir(parents=True)
    for name in ("command.h", "gpu.h"):
        shutil.copyfile(local_src / name, local_include / name)


def test(sdk, output, here, kirari_src):
    # Partage le faux pilote d'adoption et compile séparément son test d'origine.
    original_probe = here.parent / "borrowed_device_cpu.cpp"
    base, marker, _ = original_probe.read_text().partition("\nint main() {")
    if not marker:
        raise RuntimeError("structure de la sonde d'adoption différente")
    (output / "borrowed_fake.inc").write_text(base)

    flags = ["c++", "-std=c++23", "-O2", "-Wall", "-Wextra", "-Werror", "-I", str(kirari_src),
             "-I", str(here.parent), "-I", str(output), "-I", str(output / "include"),
             "-isystem", str(sdk / "include"), "-isystem", str(sdk / "include" / "ncnn")]
    for name, src in (("check_sync", original_probe), ("check_async", here / "check_fake.cpp")):
        executable = output / name
        subprocess.run([*flags, str(src), "-L", str(output), f"-Wl,-rpath,{output}", "-lncnn",
                        "-o", str(executable)], check=True)
        subprocess.run([str(executable)], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("source", "build", "sdk", "out", "kirari-src"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    here = Path(__file__).resolve().parent
    relink(args.source.resolve(), args.build.resolve(), out, here / "ncnn-20261020-vkcompute-async.patch")
    test(args.sdk.resolve(), out, here, args.kirari_src.resolve())
