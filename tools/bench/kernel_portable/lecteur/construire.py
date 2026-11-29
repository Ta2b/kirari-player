"""Clone le lecteur Release et remplace uniquement le module ZML du clone par le runtime de banc choisi."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def figer(source, dest):
    manifest = source / "plan.tsv"
    files = {"plan.tsv"}
    for row in manifest.read_text().splitlines():
        fields = row.split("\t")
        if fields[0] == "buffer" and fields[3] != "-":
            files.add(fields[3])
        elif fields[0] == "kernel":
            files.add(fields[2])
    dest.mkdir()
    sums = []
    for name in sorted(files):
        if Path(name).name != name or name in (".", ".."):
            raise ValueError(f"Chemin de paquet invalide : {name}")
        shutil.copyfile(source / name, dest / name)
        sums.append(f"{sha(dest / name)}  {name}\n")
    (dest / "SHA256SUMS").write_text("".join(sums))
    return sha(dest / "SHA256SUMS")


def compiler(build, out, checksum, moteur="triton"):
    source = Path(__file__).with_name("entry_slang.cpp" if moteur == "slang" else "entry.cpp").resolve()
    commands = json.loads((build / "compile_commands.json").read_text())
    entry, = [c for c in commands if c["file"].endswith("/src/gpu/zml/entry.cpp")]
    cc = shlex.split(entry["command"])
    obj = out / "entry.o"
    cc[cc.index("-o") + 1] = str(obj)
    cc[cc.index(entry["file"])] = str(source)
    if moteur == "slang":
        cc.remove("-DVK_NO_PROTOTYPES")
    else:
        cc.extend(["-isystem", "/opt/cuda/include"])
    cc.append(f'-D{moteur.upper()}_PACKAGE_SHA="{checksum}"')
    subprocess.run(cc, cwd=entry["directory"], check=True)
    ninja = re.search(r"^CMAKE_MAKE_PROGRAM:FILEPATH=(.+)$", (build / "CMakeCache.txt").read_text(), re.M)[1]
    line = subprocess.check_output([ninja, "-t", "commands", "kirari_backend_zml"], cwd=build, text=True).splitlines()[-1]
    link = shlex.split(line.removeprefix(": && ").removesuffix(" && :"))
    link = [arg for arg in link if not arg.startswith("-Wl,--dependency-file=")]
    link[link.index("-o") + 1] = str(out / "kirari_backend_zml.so")
    idx, = [i for i, arg in enumerate(link) if arg.endswith("/kirari_backend_zml.dir/entry.cpp.o")]
    link[idx] = str(obj)
    link.append("-lvulkan" if moteur == "slang" else "-l:libcuda.so.1")
    subprocess.run(link, cwd=build, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("build", "paquet", "clone"):
        parser.add_argument(key, type=lambda s: Path(s).resolve())
    parser.add_argument("--moteur", choices=("triton", "slang"), default="triton")
    args = parser.parse_args()
    args.clone.mkdir(parents=True, exist_ok=False)
    package_sha = figer(args.paquet, args.clone / "paquet")
    compiler(args.build, args.clone, package_sha, args.moteur)
    app = args.build / "src/app"
    for name in ("kirari", "kirari_backend_vulkan.so", "kirari_backend_tensorrt.so"):
        if (app / name).is_file():
            os.link((app / name).resolve(), args.clone / name)
    for name in ("models", "fonts"):
        if (app / name).is_dir():
            (args.clone / name).symlink_to((app / name).resolve(), target_is_directory=True)
    print(args.clone / "kirari", package_sha)
