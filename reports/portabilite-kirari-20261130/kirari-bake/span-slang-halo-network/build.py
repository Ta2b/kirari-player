"""Lie la sonde au backend Vulkan stock sans reconfigurer ni écrire son build."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock_build", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    base, out = args.stock_build.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).with_name("replay.cpp").resolve()
    entries = json.loads((base / "compile_commands.json").read_text())
    entry = next(e for e in entries if e["file"].endswith("/backend/stage_clock.cpp"))
    compile_argv = shlex.split(entry["command"])
    obj = out / "replay.o"
    compile_argv[compile_argv.index("-c") + 1] = str(source)
    compile_argv[compile_argv.index("-o") + 1] = str(obj)
    lines = subprocess.check_output(["ninja", "-t", "commands", "kirari_vk_backend_tests"], cwd=base,
                                    text=True).splitlines()
    link_argv = shlex.split(lines[-1])
    if link_argv[:2] != [":", "&&"] or link_argv[-2:] != ["&&", ":"]:
        raise ValueError("Recette d'édition de liens stock inconnue")
    link_argv = [arg for arg in link_argv[2:-2] if not arg.endswith(".o")
                 and not arg.startswith("-Wl,--dependency-file=")]
    link_argv[link_argv.index("-o") + 1] = str(out / "span_halo_network")
    first = next(i for i, arg in enumerate(link_argv) if arg.endswith("libkirari_vk_backend.a"))
    link_argv.insert(first, str(obj))
    for name, argv in (("compile", compile_argv), ("link", link_argv)):
        with (out / f"{name}.log").open("w") as log:
            print(shlex.join(argv), file=log, flush=True)
            result = subprocess.run(argv, cwd=base, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"Voir {out / (name + '.log')}")


if __name__ == "__main__":
    main()
