"""Contrôle exact C1 puis C1→C2, ou ABBA après autorisation et parité."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import re
import statistics
import subprocess
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
BUILD = REPO / "build/kirari-bake/span-slang-halo-direct"
STOCK = HERE.parents[1] / "slang-cubecl/fp16/vertical-wino"
sys.path.insert(0, str(HERE.parents[1] / "rife-fused-diagnostic"))
from mixed_reader_qualify import graphics_preflight
STOCK_SHA = {
    "odd": "1a804144d9e3af10bf30eac7c68c36e3ded699f90304adda77b4fa7604183256",
    "real": "f1628fdba8261d38f0bf37a571a5ddcf45bc00d555831ecc26b5b87bacdcc88e",
}
UUID = "GPU-734b8f77-0247-bd1e-82eb-5a94bb031e31"
DRIVER = "620.73.04"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def preflight(shape):
    stock = STOCK / f"glsl-halo-stock-{shape}.spv"
    require(sha(stock) == STOCK_SHA[shape], "module GLSL témoin modifié")
    for line in (BUILD / "SHA256SUMS").read_text().splitlines():
        digest, path = line.split(maxsplit=1)
        require(sha(REPO / path) == digest, f"artefact recompilé sans reçu : {path}")
    path = BUILD / shape
    manifest = json.loads((path / "manifest.json").read_text())
    require(manifest["shape"] == shape, "forme de fixture inattendue")
    for name, digest in manifest["files"].items():
        require(sha(path / name) == digest, f"fixture modifiée : {name}")
    return stock, path, manifest["size_wh"]


def stats(actual, oracle):
    a = np.memmap(actual, dtype="<f2", mode="r")
    b = np.memmap(oracle, dtype="<f2", mode="r")
    require(a.size == b.size and a.size > 0, "taille de sortie divergente")
    diff = 0
    peak = squared = 0.
    for i in range(0, a.size, 1 << 20):
        x, y = a[i:i + (1 << 20)], b[i:i + (1 << 20)]
        require(np.isfinite(x).all() and np.isfinite(y).all(), "sortie non finie")
        delta = np.abs(x.astype(np.float32) - y.astype(np.float32))
        peak = max(peak, float(delta.max()))
        squared += np.sum(delta.astype(np.float64) ** 2)
        diff += int(np.count_nonzero(x.view("<u2") != y.view("<u2")))
    return {"words": a.size, "different_fp16_words": diff, "max_abs": peak, "rms": (squared / a.size) ** 0.5}


def smi(query, group="gpu"):
    return subprocess.check_output(["nvidia-smi", "-i", UUID, f"--query-{group}={query}",
                                    "--format=csv,noheader,nounits"], text=True).strip()


def guard_processes(path):
    path.mkdir()
    graphics_preflight(path)


def document(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-authorized", action="store_true")
    parser.add_argument("shape", choices=("odd", "real"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--timing-after", type=Path, help="reçu qualification.json exact du même profil")
    parser.add_argument("--layers", type=int, choices=(1, 2), default=2)
    p = parser.parse_args()
    require(p.local_authorized, "créneau RTX à confirmer avec le coordinateur")
    stock, fixture, (w, h) = preflight(p.shape)
    shader = BUILD / "halo-relu.spv"
    identity = {"shape": p.shape, "shader_sha256": sha(shader), "replay_sha256": sha(BUILD / "replay"),
                "stock_sha256": sha(stock), "fixture_sha256": sha(fixture / "manifest.json")}
    if p.timing_after:
        prior = json.loads(p.timing_after.read_text())
        require(prior["identity"] == identity and (result := prior["layers"][str(p.layers)])["exact"],
                "qualification préalable absente ou différente")
        wanted_sha = result["stock_sha256"]
    p.out.mkdir(parents=True)
    with Path("/run/user/1000/kirari-banc-zml-1000.lock").open("rb") as l1, (
            REPO / "build/chantier-nvidia/rtx.lock").open("rb") as l2:
        for lock in (l1, l2):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(smi("uuid,driver_version") == f"{UUID}, {DRIVER}", "UUID ou pilote différent")
        guard_processes(p.out / "graphics-guard-before")
        (p.out / "gpu-before.csv").write_text(smi("temperature.gpu,power.draw,clocks.sm,clocks.mem") + "\n")

        def run(arm, layers, label, mode):
            output = p.out / f"{label}.f16"
            cmd = [BUILD / "replay", "--local-authorized", arm, str(layers), stock, shader, fixture, output,
                   str(w), str(h), mode]
            document(p.out / f"{label}.argv.json", list(map(str, cmd)))
            log = p.out / f"{label}.log"
            guard_processes(p.out / f"{label}-graphics-before")
            with log.open("w") as stream:
                subprocess.run(cmd, check=True, stdout=stream, stderr=subprocess.STDOUT, timeout=25)
            guard_processes(p.out / f"{label}-graphics-after")
            return output, log

        try:
            if not p.timing_after:
                results = {}
                for layers in (1, 2):
                    a, _ = run("stock", layers, f"stock-{layers}", "verify")
                    b, _ = run("slang", layers, f"slang-{layers}", "verify")
                    exact = sha(a) == sha(b)
                    results[str(layers)] = {"exact": exact, "stock_sha256": sha(a), "slang_sha256": sha(b),
                                            "stock_vs_fp64": stats(a, fixture / f"c{layers}.ref.f16"),
                                            "slang_vs_stock": stats(b, a)}
                    document(p.out / "qualification.json", {"identity": identity, "layers": results})
                    require(exact, f"profil {layers} non exact, mesure refusée")
            else:
                arms = []
                for i, arm in enumerate(("stock", "slang", "slang", "stock")):
                    output, log = run(arm, p.layers, f"{i}-{arm}", "5")
                    require(sha(output) == wanted_sha, "sortie du banc différente de la qualification")
                    samples = list(map(float, re.findall(r"^gpu_us_\d+\t(.+)$", log.read_text(), re.M)))
                    require(len(samples) == 10, "chronométrage incomplet")
                    arms.append({"arm": arm, "samples_us": samples, "median_us": statistics.median(samples)})
                document(p.out / "timing.json", {"identity": identity, "layers": p.layers, "abba": arms})
        finally:
            (p.out / "gpu-after.csv").write_text(smi("temperature.gpu,power.draw,clocks.sm,clocks.mem") + "\n")


if __name__ == "__main__":
    main()
