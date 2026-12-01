#!/usr/bin/env python3
"""Vérifie une plage du HALO coopmat stock avec les mêmes poids et le même ordre de produits."""

import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from compare import CHANNELS, HALO, HEIGHT, ROOT, WIDTH, WINO, dump, load, need, preflight, sha


BUILD = ROOT / "build/chantier-nvidia/upgrade-11.5-20261130"
STOCK = BUILD / "src/src/gpu/vulkan/shaders"
FIRST, END = 127, 258


def replace(source, old, new):
    need(source.count(old) == 1, "source HALO différente du modèle attendu")
    return source.replace(old, new)


def prepare(out):
    out.mkdir()
    source = STOCK / "net_conv_coopmat.glsl"
    code = source.read_text()
    code = replace(code, "const uint NT = ",
                   "layout(constant_id = 40) const uint BAND_FIRST = 0u;\n"
                   "layout(constant_id = 41) const uint BAND_END = 0u;\n\n"
                   "const uint NT = ")
    code = replace(code, "uint row0 = gl_WorkGroupID.y * ROWS;",
                   "uint row0 = BAND_FIRST + gl_WorkGroupID.y * ROWS;\n"
                   "  if (row0 >= BAND_END) return;")
    code = replace(code, "oy_h < HOUT && x0 < WOUT", "oy_h < BAND_END && x0 < WOUT")
    code = replace(code, "if (c < CIN && iy >= 0 && iy < int(HIN) && ix >= 0 && ix < int(WIN))",
                   "if (c < CIN && iy >= max(0, int(BAND_FIRST) - int(PT)) &&\n"
                   "        iy < min(int(HIN), int(BAND_END + (KH - 1u) * DH) - int(PT)) &&\n"
                   "        ix >= 0 && ix < int(WIN))")
    patched = out / source.name
    patched.write_text(code)
    wrapper = out / "net_conv_coopmat_f16.comp"
    wrapper.write_bytes((STOCK / wrapper.name).read_bytes())
    base = out / "spec.spv"
    shader = out / "halo-band.spv"
    constants = load(WINO / "shader-plan.json")["arms"]["glsl-halo-stock-real"]["const"]
    need(set(constants) == {str(i) for i in range(40)} and constants["38"] == 1
         and constants["18"] == 1 and constants["19"] == 1 and constants["34"] == 0,
         "spécialisation stock HALO attendue")
    constants.update({"40": FIRST, "41": END})
    commands = [
        ["glslc", "--target-env=vulkan1.2", "-Werror", "-O",
         "-I", str(BUILD / "build/src/kernels/glsl"), "-I", str(STOCK), wrapper, "-o", base],
        ["spirv-opt", "--set-spec-const-default-value", " ".join(f"{k}:{v}" for k, v in constants.items()),
         "--freeze-spec-const", "--fold-spec-const-op-composite", base, "-o", shader],
        ["spirv-val", "--target-env", "vulkan1.2", shader],
    ]
    for command in commands:
        subprocess.run(command, check=True, timeout=30)
    dump(out / "build.json", {"source_sha256": sha(source), "spirv_sha256": sha(shader),
                              "range": [FIRST, END], "input_range": [FIRST - 1, END + 1],
                              "commands": [[str(arg) for arg in command] for command in commands]})


def verify(out, work):
    shaders, expected = preflight(work)
    receipt = load(out / "build.json")
    shader = out / "halo-band.spv"
    need(receipt["range"] == [FIRST, END] and receipt["spirv_sha256"] == sha(shader), "reçu du shader")
    env = {**os.environ, "VK_ICD_FILENAMES": "/usr/share/vulkan/icd.d/nvidia_icd.json",
           "VK_DRIVER_FILES": "/usr/share/vulkan/icd.d/nvidia_icd.json", "XDG_CACHE_HOME": str(out / "cache")}
    lock = f"/run/user/{os.getuid()}/kirari-banc-zml-{os.getuid()}.lock"
    with open(lock, "rb") as shared, (ROOT / "build/chantier-nvidia/rtx.lock").open("rb") as project:
        for handle in (shared, project):
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with tempfile.TemporaryDirectory(prefix="kirari-halo-band-", dir="/tmp") as directory:
            p = Path(directory)
            for name, spv in (("stock", shaders[HALO]), ("band", shader)):
                command = [work / "probe", "run", HALO, spv, work / "fixture", p / name, "1"]
                with (out / f"{name}.log").open("x") as log:
                    subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT, env=env, timeout=45)
            stock_sha = sha(p / "stock")
            need(stock_sha == expected[HALO], "le témoin diffère de la sortie HALO historique")
            shape = (HEIGHT, WIDTH, CHANNELS)
            stock = np.memmap(p / "stock", dtype="<u2", shape=shape, mode="r")
            band = np.memmap(p / "band", dtype="<u2", shape=shape, mode="r")
            need(np.array_equal(stock[FIRST:END], band[FIRST:END]), "différence dans la plage")
            need(np.all(band[:FIRST] == 0x7e00) and np.all(band[END:] == 0x7e00), "écriture hors plage")
            dump(out / "quality.json", {"stock_sha256": stock_sha, "band_sha256": sha(p / "band"),
                                         "range": [FIRST, END], "equal_codes": (END-FIRST)*WIDTH*CHANNELS,
                                         "guard_codes": (HEIGHT-END+FIRST)*WIDTH*CHANNELS})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--verify-with", type=Path)
    args = cli.parse_args()
    if args.verify_with is None:
        prepare(args.out.resolve())
    else:
        verify(args.out.resolve(), args.verify_with.resolve())
