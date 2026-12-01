#!/usr/bin/env python3
"""Relie une seule unité diagnostique ; le lecteur qualifié et son build restent intacts."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import shlex
import subprocess


REPORT = Path(__file__).resolve().parent
ROOT = REPORT.parents[1]
CAMPAIGN = ROOT / "build/chantier-nvidia"
BASE = CAMPAIGN / "upgrade-11.5-20261130"
BUILD = BASE / "build"
EXACT = BASE / "cert-exact-stage/stage"
SRC = BASE / "src/src/app/play/placebo_export.cpp"
OUT = BASE / "export-dither-isolation"
TARGET = OUT / "stage/kirari"
HEADER = REPORT / "export-dither-probe.h"
OBJ = OUT / "placebo_export.cpp.o"
OVERLAY = OUT / "placebo_export.cpp"
CONTROL = False
IDENTITIES = (
    "d4945a8f8da6c82cfa146fd9d7fac7a56208e58910d48d2c41f86dc308659443",
    "bf9eff907b8440cbc9fdc20e1b686a55f6cd0ec3add5735640282288adc41dd4",
    "cdbf793c8070fb7e1c3cd39ef8f5abe2c936458e38f076f82044a6913433f1c6",
)


def use_113_reference():
    global BUILD, EXACT, SRC, OUT, TARGET, OBJ, OVERLAY, IDENTITIES
    provenance = Path("/tmp/kirari-rife-verdict-v3.9Xrwaa")
    BUILD = provenance / "build"
    SRC = provenance / "src/src/app/play/placebo_export.cpp"
    EXACT = CAMPAIGN / "qualification-cloud-module-2dd6daf-20261130/stage"
    OUT = BASE / "export-dither-isolation-113-reference"
    TARGET, OBJ, OVERLAY = OUT / "stage/kirari", OUT / OBJ.name, OUT / OVERLAY.name
    IDENTITIES = (
        "181aa7928cd8ccfe0622ba7e7f37c3ba31bf02e5d34853b039f013fde102a3ce",
        "2edf8176c10eca6a55520fe1a2e743b154f0e31d80c131c09ca76db104e95d02",
        "386e08bd59cc389d9d11c2764cec2caa3005a57e8611683eae06f6652e33c443",
    )


def use_dither_control():
    global CONTROL, HEADER, OUT, TARGET, OBJ, OVERLAY
    CONTROL = True
    HEADER = REPORT / "export-dither-control.h"
    OUT = OUT.with_name(OUT.name.replace("isolation", "control"))
    TARGET, OBJ, OVERLAY = OUT / "stage/kirari", OUT / OBJ.name, OUT / OVERLAY.name


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def authentic(path, digest):
    require(sha(path) == digest, f"Empreinte inattendue : {path}")


def commands():
    authentic(SRC, "83b358409fab4adac30c51a3421dc703aa477894eb18e4265a3f80bc639c64a9")
    authentic(EXACT / "kirari", IDENTITIES[0])
    authentic(EXACT / "kirari_backend_tensorrt.so", IDENTITIES[1])
    authentic(BUILD / "src/app/libkirari_app.a", IDENTITIES[2])
    compdb = json.loads((BUILD / "compile_commands.json").read_text())
    matches = [item for item in compdb if Path(item["file"]) == SRC]
    require(len(matches) == 1 and Path(matches[0]["directory"]) == BUILD, "Unité de compilation inattendue")
    compile_cmd = shlex.split(matches[0]["command"])
    require(compile_cmd[compile_cmd.index("-c") + 1] == str(SRC), "Entrée compilation inattendue")
    compile_cmd[compile_cmd.index("-c") + 1] = str(OVERLAY)
    compile_cmd[compile_cmd.index("-o") + 1] = str(OBJ)

    lines = subprocess.check_output(["ninja", "-t", "commands", "src/app/kirari"], cwd=BUILD, text=True)
    last = shlex.split(lines.splitlines()[-1])
    require(last[:2] == [":", "&&"] and last[-2:] == ["&&", ":"], "Séquence d'édition de liens inattendue")
    link_cmd = last[2:-2]
    require("&&" not in link_cmd and link_cmd[link_cmd.index("-o") + 1] == "src/app/kirari", "Cible de lien inattendue")
    link_cmd[link_cmd.index("-o") + 1] = str(TARGET)
    depfile = "-Wl,--dependency-file=src/app/CMakeFiles/kirari.dir/link.d"
    require(link_cmd.count(depfile) == 1, "Fichier de dépendances de lien inattendu")
    link_cmd[link_cmd.index(depfile)] = f"-Wl,--dependency-file={OUT / 'link.d'}"
    archive = "src/app/libkirari_app.a"
    require(link_cmd.count(archive) == 1, "Archive du lecteur absente ou ambiguë")
    link_cmd.insert(link_cmd.index(archive), str(OBJ))  # résout l'unité avant l'archive originale
    return compile_cmd, link_cmd


def patched_source():
    original = SRC.read_text()
    include = '#include "app/play/placebo_export.h"'
    site = "  const bool rendered = pl_render_image(renderer_, &image, &target, &params);"
    require(original.count(include) == 1 and original.count(site) == 1, "Site de sonde absent ou ambigu")
    addition = r'''
  if (rendered && frame.pts_us == 501000 && !grade_ && !packed &&
      setup_.width == 3840 && setup_.height == 2160 && setup_.layout == exporter::Layout::Yuv420p10) {
    std::fprintf(stderr, "EXPORT-PROBE input pts=%lld slot=%u generation=%u ready=%llu source=%d\n",
                 static_cast<long long>(frame.pts_us), frame.slot, frame.generation,
                 static_cast<unsigned long long>(frame.ready_value), static_cast<int>(frame.left == frame.right));
    const bool proof = export_dither_probe::run(s.log, gpu, image, target, params);
    std::fprintf(stderr, "EXPORT-PROBE result %s\n", proof ? "ok" : "failure");
  }'''
    if CONTROL:
        addition = r'''
  if (rendered && (frame.pts_us == 501000 || frame.pts_us == 605000 || frame.pts_us == 730000) &&
      !grade_ && !packed && setup_.width == 3840 && setup_.height == 2160 &&
      setup_.layout == exporter::Layout::Yuv420p10) {
    const bool proof = export_dither_probe::control(s.log, gpu, image, target, params, frame.pts_us);
    std::fprintf(stderr, "DITHER-CONTROL result %lld source=%d %s\n", static_cast<long long>(frame.pts_us),
                 static_cast<int>(frame.left == frame.right), proof ? "ok" : "failure");
  }'''
    return original.replace(include, f'{include}\n#include "{HEADER}"').replace(site, site + addition)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="compiler et lier hors du build original")
    parser.add_argument("--stack", choices=("11.3", "11.5"), default="11.5")
    parser.add_argument("--dither-control", action="store_true", help="témoin de conversion sans tramage")
    args = parser.parse_args()
    if args.stack == "11.3":
        use_113_reference()
    if args.dither_control:
        use_dither_control()
    compile_cmd, link_cmd = commands()
    source = patched_source()
    print(f"Une unité, une édition de liens, stage privé : {TARGET}", flush=True)
    if not args.build:
        return
    with open("/run/user/1000/kirari-banc-zml-1000.lock", "rb") as global_lock, (
        ROOT / "build/chantier-nvidia/rtx.lock"
    ).open("rb") as local_lock:
        for lock in (global_lock, local_lock):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        OUT.mkdir()
        TARGET.parent.mkdir()
        for entry in EXACT.iterdir():
            if entry.name != "kirari":
                (TARGET.parent / entry.name).symlink_to(entry, target_is_directory=entry.is_dir())
        OVERLAY.write_text(source)
        (OUT / "commands.json").write_text(json.dumps([compile_cmd, link_cmd], indent=2) + "\n")
        with (OUT / "build.log").open("wb") as log:
            for command in (compile_cmd, link_cmd):
                subprocess.run(command, cwd=BUILD, stdout=log, stderr=subprocess.STDOUT, check=True)
        anchor = b"DITHER-CONTROL result" if CONTROL else b"EXPORT-PROBE result"
        require(anchor in TARGET.read_bytes(), "Sonde non liée au lecteur")
        sources = [HEADER, OVERLAY, OBJ, TARGET]
        if CONTROL:
            sources.append(REPORT / "export-dither-probe.h")
        (OUT / "build.sha256").write_text("".join(f"{sha(p)}  {p}\n" for p in sources))


if __name__ == "__main__":
    main()
