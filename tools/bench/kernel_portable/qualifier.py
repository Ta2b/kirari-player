"""Rejoue la capture C64 et contrôle les codes FP16 du bord et de l'intérieur contre le stencil natif."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "zml"))
from serie import essai_exclusif


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def differences(output, oracle, w, h):
    values = [np.memmap(path, "<f2", "r").reshape(h, w, 64) for path in (output, oracle)]
    regions = {name: {"pixels": 0, "codes_differents": 0, "non_finis": 0, "sse": 0., "maximum": 0.}
               for name in ("bords", "interieur")}
    for y in range(h):
        for name, mask in (("bords", [0, -1]), ("interieur", slice(1, -1))) if 0 < y < h-1 else (("bords", slice(None)),):
            region = regions[name]
            a, b = [v[y, mask] for v in values]
            region["pixels"] += a.shape[0]
            region["codes_differents"] += int(np.count_nonzero(a.view("<u2") != b.view("<u2")))
            d = a.astype(np.float64) - b.astype(np.float64)
            bad = ~np.isfinite(d)
            region["non_finis"] += int(np.count_nonzero(bad))
            if bad.any():
                d[bad] = 0.
            region["maximum"] = max(region["maximum"], float(np.max(np.abs(d))))
            region["sse"] += float(np.sum(d*d))
    for region in regions.values():
        region["rms"] = (region.pop("sse") / (region["pixels"] * 64)) ** .5
    return regions


def run(args, w, h, count, opts, temp, label):
    result = temp / "sortie.f16"
    binary = args.construction / "c64"
    weights, activation = args.fixture / "poids.bin", args.fixture / "activations.f16"
    golden = args.references / f"cuda-direct-{w}x{h}.f16"
    command = [binary, activation, weights, result, str(w), str(h), str(count), args.construction, *opts]
    process = subprocess.run(command, capture_output=True, text=True, timeout=160)
    log = args.construction / (label + ".log")
    log.write_text(process.stdout + process.stderr)
    if process.returncode:
        raise RuntimeError(f"{label} : code {process.returncode}, voir {log}")
    lines = [line.split("\t") for line in process.stdout.splitlines() if "\t" in line]
    gpu = [float(v) for key, v in lines if key == "gpu_us"]
    if len(gpu) != count:
        raise ValueError(f"{count} timestamps GPU attendus")
    properties = {k:v for k,v in lines if k != "gpu_us"}
    shader = Path(properties["shader"].strip('"'))
    if digest(golden) not in args.sommes:
        raise ValueError(f"SHA256 natif inconnu pour {golden}")
    scores = differences(result, golden, w, h)
    for region in scores.values():
        if region["non_finis"]:
            raise ValueError(f"{label} contient des composantes non finies")
    return {"taille": [w, h], "source": digest(activation), "poids": digest(weights), "témoin": digest(golden),
            "sortie": digest(result), "spirv": digest(shader), "vulkan": properties, "gpu_us": gpu,
            "mediane_us": float(np.median(gpu)), "p95_us": float(np.percentile(gpu, 95)), "qualite": scores}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("construction", "fixture", "references"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--spirv", type=Path)
    parser.add_argument("--rapport", type=Path, required=True)
    parser.add_argument("--temp", type=Path)
    args = parser.parse_args()
    args.sommes = (args.references / "SHA256SUMS").read_text().split()
    variants = [("coop", ["--spirv", str(args.spirv)] if args.spirv else [])]
    if not args.spirv:
        variants.append(("generique", ["--generic"]))
    report = {}
    with essai_exclusif(), tempfile.TemporaryDirectory(dir=args.temp) as td:
        for mode, opts in variants:
            for w,h,rep in [(31,17,4), (960,540,32)] if mode=="coop" else [(31,17,4)]:
                label = f"{mode}-{w}x{h}"
                data = run(args, w, h, rep, opts, Path(td), label)
                report[label] = data
                args.rapport.write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n")
                print(label, data["mediane_us"], data["p95_us"], data["qualite"], flush=True)


if __name__ == "__main__":
    main()
