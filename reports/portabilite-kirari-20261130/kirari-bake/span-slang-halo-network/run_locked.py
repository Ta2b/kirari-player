"""Rejeu résident du graphe SPAN Vulkan exact avec substitution HALO Slang facultative."""
import argparse
import csv
import fcntl
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(HERE.parents[1] / "rife-fused-diagnostic"))
from mixed_reader_qualify import graphics_preflight

BAKE = REPO / "build/kirari-bake"
BUILD = BAKE / "span-slang-halo-network"
SHADER = BUILD / "halo-dense.spv"
INPUT = BAKE / "span-native-graph/package-v2/captured/input.f16"
ORACLE = REPO / "build/chantier-nvidia/graph-recipe-probe/span-vulkan-replay-v1/auto-full-b128/reference.raw"
PROFILE = BAKE / "vulkan-shared-models-qualification-v1/reference-profile/cache/kirari/engines/vulkan"
ARTIFACTS = {
    "f32": ("b29b2451673ccf33", "8611867e5ab13ea44a8637294a6eb76b5acb888c9bdf4528c84d8cd99d1f7234"),
    "acc16": ("f2a1ce6498adc70f", "528064e99fcc02075e5d641f3db790f01e55aafa07d323c919ad29d319a356bb"),
}
ORACLE_SHA = "88ecdbfe08b1eb8018de391dd3ffe3f4af329c6281de79f576d8f34a33e0835c"
STOCK_ACC16_SHA = "ecc7fed7614bf31d5ab1a3ca09d9f37a72fb9a7c664c101c7e4d352f80de0bfe"
OUTPUT_4K_BYTES = 3 * 2160 * 3840 * 2


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


def cpu_plan(out, artifact, arm, binary):
    with (out / f"{arm}.plan").open("w") as stream:
        subprocess.run([binary, "--plan", artifact, SHADER, arm], check=True, stdout=stream, timeout=30)


def oracle_metrics(path):
    pixels = 2160 * 3840
    a = np.memmap(path, dtype="<f2", mode="r", shape=(3, pixels))
    b = np.memmap(ORACLE, dtype="<f4", mode="r", shape=(3, pixels))
    delta = np.abs(a.astype(np.float32) - b)
    require(np.isfinite(delta).all(), "Oracle ou résultat non fini")
    mse = np.mean(np.square(delta), axis=1, dtype=np.float64)
    db = [-10 * np.log10(x) if x else None for x in mse]
    require(all(x is None or x >= 55 for x in db), "Témoin sous la garde image existante de 55 dB")
    return {"psnr_per_channel": db, "mae": float(np.mean(delta, dtype=np.float64)),
            "max_abs": float(delta.max()), "oracle_sha256": ORACLE_SHA}


def build_identity(build, arm, precision, digest):
    build = build.resolve()
    require(build == BUILD or (precision == "acc16" and build.parent == BAKE),
            "Binaire acc16 en dehors du dossier de banc")
    binary = build / "span_halo_network"
    identity = {"arm": arm, "precision": precision, "input": sha(INPUT), "artifact": digest,
                "binary": sha(binary), "dense_shader": sha(SHADER)}
    if precision == "acc16":
        identity["acc16_shader"] = sha(build / "halo-acc16.spv")
    elif arm == "all":
        identity["stride_shader"] = sha(BUILD / "halo-stride.spv")
    return binary, identity


def direct_qualification(receipt, identity):
    raw = receipt.read_bytes()
    prior = json.loads(raw)
    require(prior.get("identity") == identity and prior.get("fp16_exact") is True,
            f"Qualification directe incompatible : {receipt}")
    require(prior.get("output_sha256") == prior.get("candidate_sha256") == STOCK_ACC16_SHA and
            prior.get("vs_independent", {}).get("oracle_sha256") == ORACLE_SHA,
            f"SHA 4K ou oracle indépendant différent : {receipt}")
    stock, candidate = (receipt.parent / name for name in ("stock.f16", "all.f16"))
    require(all(path.stat().st_size == OUTPUT_4K_BYTES and sha(path) == STOCK_ACC16_SHA
                for path in (stock, candidate)), f"Sortie 4K qualifiée différente : {receipt}")
    return stock, {"path": str(receipt.resolve()), "sha256": hashlib.sha256(raw).hexdigest()}


def timing_samples(output):
    with Path(str(output) + ".csv").open() as stream:
        rows = list(csv.DictReader(stream))
    require([row["sample"] for row in rows] == [str(i) for i in range(8)], "Série incomplète")
    times = [float(row["service_ms"]) for row in rows]
    require(all(math.isfinite(x) and x > 0 for x in times), "Chronométrage invalide")
    return {"samples_service_ms": times, "median_ms": statistics.median(times)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cpu-plan", action="store_true")
    mode.add_argument("--local-authorized", action="store_true")
    parser.add_argument("arm", choices=("b3", "dense", "all"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--precision", choices=("f32", "acc16"), default="f32")
    parser.add_argument("--timing-after", type=Path)
    parser.add_argument("--candidate-build", type=Path, default=BUILD)
    parser.add_argument("--compare-build", type=Path, help="Second build Slang, pour ABBA direct acc16 all")
    parser.add_argument("--compare-timing-after", type=Path, help="Reçu de parité du second build Slang")
    args = parser.parse_args()
    if args.compare_build:
        require(args.precision == "acc16" and args.arm == "all", "ABBA direct réservé à acc16 all")
        require(bool(args.timing_after) == bool(args.compare_timing_after) and
                (args.cpu_plan or args.timing_after), "Deux reçus 4K exigés pour l'ABBA direct")
    else:
        require(not args.compare_timing_after, "--compare-timing-after exige --compare-build")

    key, digest = ARTIFACTS[args.precision]
    artifact, = PROFILE.glob(f"*Balanced*-{key}.ajpvk")
    require(sha(artifact) == digest, "Cache témoin différent")
    binary, identity = build_identity(args.candidate_build, args.arm, args.precision, digest)
    if args.compare_build:
        compare_binary, compare_identity = build_identity(args.compare_build, args.arm, args.precision, digest)
        require(identity["acc16_shader"] != compare_identity["acc16_shader"], "Deux modules Slang distincts exigés")
        pair = {"mode": "direct-acc16", "order": ["A", "B", "B", "A"],
                "stock_output_sha256": STOCK_ACC16_SHA,
                "variants": {"A": {"binary_path": str(binary), "identity": identity},
                             "B": {"binary_path": str(compare_binary), "identity": compare_identity}}}
        if args.timing_after:
            require(sha(ORACLE) == ORACLE_SHA, "Oracle indépendant différent")
            for label, receipt in (("A", args.timing_after), ("B", args.compare_timing_after)):
                variant = pair["variants"][label]
                stock, variant["qualification"] = direct_qualification(receipt, variant["identity"])
                variant["qualified_stock"] = str(stock.resolve())

    args.out.mkdir(parents=True)
    if args.compare_build:
        for label, variant in pair["variants"].items():
            path = args.out / label
            path.mkdir()
            cpu_plan(path, artifact, "stock", variant["binary_path"])
            cpu_plan(path, artifact, args.arm, variant["binary_path"])
        for arm in ("stock", args.arm):
            require((args.out / "A" / f"{arm}.plan").read_bytes() ==
                    (args.out / "B" / f"{arm}.plan").read_bytes(), f"Prévol différent pour {arm}")
    else:
        cpu_plan(args.out, artifact, "stock", binary)
        cpu_plan(args.out, artifact, args.arm, binary)
    if args.cpu_plan:
        dump(args.out / "cpu-plan.json", pair if args.compare_build else identity)
        return
    prior = None
    if not args.compare_build:
        require(sha(ORACLE) == ORACLE_SHA, "Oracle indépendant différent")
        if args.timing_after:
            prior = json.loads(args.timing_after.read_text())
            require(prior["identity"] == identity and prior["fp16_exact"] and
                    sha(args.timing_after.parent / "stock.f16") == prior["output_sha256"],
                    "Qualification préalable incompatible")

    with Path("/run/user/1000/kirari-banc-zml-1000.lock").open("rb") as l1, (
            REPO / "build/chantier-nvidia/rtx.lock").open("rb") as l2:
        for fd in (l1, l2):
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        driver = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,driver_version",
                                          "--format=csv,noheader,nounits"], text=True).strip()
        require(driver == "GPU-734b8f77-0247-bd1e-82eb-5a94bb031e31, 620.73.04", "RTX/pilote différent")

        def run(run_binary, arm, name, qualified=None):
            guard = args.out / (name + "-guard")
            guard.mkdir()
            graphics_preflight(guard)
            target = args.out / (name + ".f16")
            cmd = [run_binary, "--local-authorized", artifact, SHADER, arm, INPUT, target]
            if qualified:
                cmd.append(qualified)
            dump(args.out / (name + ".argv.json"), list(map(str, cmd)))
            with (args.out / (name + ".log")).open("w") as stream:
                subprocess.run(cmd, check=True, stdout=stream, stderr=subprocess.STDOUT, timeout=45)
            return target

        if args.compare_build:
            samples = []
            for i, label in enumerate(pair["order"]):
                variant = pair["variants"][label]
                output = run(variant["binary_path"], args.arm, f"{i}-{label}", variant["qualified_stock"])
                require(sha(output) == STOCK_ACC16_SHA, "Sortie chronométrée différente")
                samples.append({"variant": label, "arm": args.arm, **timing_samples(output)})
            dump(args.out / "timing.json", {**pair, "gpu": driver, "samples": samples})
        elif prior is None:
            stock = run(binary, "stock", "stock")
            candidate = run(binary, args.arm, args.arm)
            baseline = sha(stock)
            exact = baseline == sha(candidate)
            dump(args.out / "qualification.json", {"identity": identity, "fp16_exact": exact,
                 "output_sha256": baseline, "candidate_sha256": sha(candidate),
                 "vs_independent": oracle_metrics(stock)})
            require(exact, "Sorties FP16 différentes, chronométrage refusé")
        else:
            samples = []
            for i, arm in enumerate(("stock", args.arm, args.arm, "stock")):
                output = run(binary, arm, f"{i}-{arm}", args.timing_after.parent / "stock.f16")
                require(sha(output) == prior["output_sha256"], "Sortie chronométrée différente")
                samples.append({"arm": arm, **timing_samples(output)})
            dump(args.out / "timing.json", {"identity": identity, "samples": samples})


if __name__ == "__main__":
    main()
