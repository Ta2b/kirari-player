"""Mesure les variantes du stencil et vérifie chaque résultat avec l'oracle CUDA."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "zml"))
from serie import essai_exclusif


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def differences(result, reference, w, h):
    actual = np.memmap(result, dtype="<f2", mode="r", shape=(h, w, 64))
    golden = np.memmap(reference, dtype="<f2", mode="r", shape=(h, w, 64))
    squared = peak = 0.0
    styles = {"bords": [0, 0.0, 0.0], "interieur": [0, 0.0, 0.0]}
    for r in range(h):
        delta = actual[r].astype(np.float64) - golden[r].astype(np.float64)
        if not np.isfinite(delta).all():
            raise ValueError(f"Valeur Winograd non finie à la ligne {r}")
        squared += float(np.square(delta).sum())
        peak = max(peak, float(np.abs(delta).max()))
        borders = (("bords", delta),) if r in (0, h-1) else (
            ("bords", delta[[0,-1]]), ("interieur", delta[1:-1]))
        for name, values in borders:
            region = styles[name]
            region[0] += values.size
            region[1] += float(np.square(values).sum())
            region[2] = max(region[2], float(np.abs(values).max()))
    return {"rms": (squared / (w * h * 64))**.5, "max_abs": peak,
            **{n: {"rms": (s / count)**.5, "max_abs": m}
               for n, (count, s, m) in styles.items()}}


def passes(args, cases, folder):
    oracle = {size: args.oracle / f"cuda-direct-{size[0]}x{size[1]}.f16"
              for size in ((31, 17), (960, 540))}
    reference = {size: digest(file) for size, file in oracle.items()}
    result = folder / "sortie.f16"
    report = {}
    for name, shader, weights, tw, th, *extra in cases:
        taps, = extra or ("9",)
        runs = []
        for w, h, count in ((31, 17, 1), (960, 540, args.iterations)):
            command = [args.banc, args.activation, weights, result, str(w), str(h), str(count),
                       args.banc.parent, "--spirv", shader, "--tile", tw, th, "--taps", taps]
            log = subprocess.run(command, text=True, capture_output=True)
            (args.sortie / f"{name}-{w}x{h}.log").write_text(log.stdout + log.stderr)
            log.check_returncode()
            if taps == "12":
                quality = differences(result, oracle[w, h], w, h)
            elif digest(result) != reference[w, h]:
                raise ValueError(f"Sortie {name} {w}x{h} différente de la référence")
            else:
                quality = {"codes_exacts": w * h * 64}
            samples = [float(row.split()[1]) for row in log.stdout.splitlines() if row.startswith("gpu_us\t")]
            if len(samples) != count:
                raise ValueError(f"Nombre inattendu de mesures pour {name}")
            runs.append({"ms_mediane": statistics.median(samples) / 1000,
                         "ms_p95": sorted(samples)[(95 * count + 99) // 100 - 1] / 1000,
                         **quality})
        report[name] = runs
        (args.sortie / "rapport.json").write_text(json.dumps(report, indent=2) + "\n")
        print(name, *runs, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("banc", "activation", "oracle", "sortie", "manifest"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--temp", type=Path)
    parser.add_argument("--iterations", type=int, default=40)
    args = parser.parse_args()
    args.sortie.mkdir(exist_ok=True, parents=True)
    cases = [line.split("\t") for line in args.manifest.read_text().splitlines() if line]
    with essai_exclusif(), tempfile.TemporaryDirectory(dir=args.temp) as directory:
        passes(args, cases, Path(directory))


if __name__ == "__main__":
    main()
