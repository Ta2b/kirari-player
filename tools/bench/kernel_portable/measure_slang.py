"""Chronométrer le SPIR-V de C1 sur les données du banc natif et contrôler chaque code FP16."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "zml"))
from serie import essai_exclusif


def comparison(test, reference, width, height):
    shape = (height, width, 64)
    actual = np.memmap(test, "<u2", "r").reshape(shape)
    expected = np.memmap(reference, "<u2", "r").reshape(shape)
    different = borders = 0
    squared = peak = 0.0
    for row in range(height):
        mask = actual[row] != expected[row]
        different += int(mask.sum())
        borders += int(mask.sum() if row in (0, height - 1) else mask[[0, -1]].sum())
        delta = actual[row].view("<f2").astype("f8") - expected[row].view("<f2").astype("f8")
        if not np.isfinite(delta).all():
            raise ValueError(f"valeur non finie, ligne {row}")
        squared += (delta * delta).sum()
        peak = max(peak, float(np.abs(delta).max()))
    return dict(codes=actual.size, codes_differents=different, codes_bords_differents=borders,
                rms=float(np.sqrt(squared / actual.size)), max_abs=peak)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("banc", "shader", "capture", "poids", "oracles", "rapport"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--temp", type=Path)
    parser.add_argument("--tile", nargs=2, type=int, default=(16,4))
    args = parser.parse_args()
    args.rapport.mkdir(parents=True, exist_ok=True)
    report = {"sha256": {name: digest(getattr(args, name)) for name in ("banc", "shader", "capture", "poids")},
              "passages": []}
    target = args.rapport / "rapport.json"
    for index, (width, height, count) in enumerate([(31, 17, 1), (960, 540, 80), (960, 540, 80)]):
        oracle = args.oracles / f"cuda-direct-{width}x{height}.f16"
        if oracle.stat().st_size != width * height * 128:
            raise ValueError("taille de l’oracle incompatible")
        with essai_exclusif(), tempfile.TemporaryDirectory(dir=args.temp) as folder:
            output = Path(folder) / "sortie.f16"
            log = args.rapport / f"passage-{index + 1}.tsv"
            command = [args.banc, args.capture, args.poids, output, str(width), str(height),
                       str(count), args.banc.parent, "--spirv", args.shader, "--tile", *map(str,args.tile)]
            with log.open("w") as stream:
                subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)
            quality = comparison(output, oracle, width, height)
            rows = [line.split("\t", 1) for line in log.read_text().splitlines() if "\t" in line]
            times = [float(value) for tag, value in rows if tag == "gpu_us"]
            if len(times) != count or min(times) <= 0:
                raise ValueError("durées GPU manquantes")
            result = {"width": width, "height": height, "count": count, "sha256_oracle": digest(oracle),
                      "sha256_sortie": digest(output), "qualite": quality,
                      "gpu": dict(rows)["device"], "mediane_us": float(np.median(times)),
                      "p95_us": float(np.percentile(times, 95))}
            report["passages"].append(result)
            target.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
            print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
