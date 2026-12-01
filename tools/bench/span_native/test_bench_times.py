"""Test matériel du fichier de temps du banc SPAN (à lancer sous verrou GPU)."""

import argparse
import math
from pathlib import Path
import struct
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="kirari-span-times-") as folder:
        root = Path(folder)
        source = root / "input.f32"
        source.write_bytes(struct.pack("<" + "f" * (3 * 64 * 64), *(
            (i % 257) / 256 for i in range(3 * 64 * 64)
        )))
        output, samples = root / "output.f32", root / "samples-ms.txt"
        command = [str(args.binary.resolve()), str(args.model.resolve()), "64", "64", str(source),
                   str(output), "--fp16", "--bench", "7", "--bench-times", str(samples)]
        run = subprocess.run(command, capture_output=True, text=True, timeout=60)
        assert run.returncode == 0, run.stderr
        assert output.stat().st_size == 3 * 128 * 128 * 4
        timings = [float(line) for line in samples.read_text().splitlines()]
        assert len(timings) == 7 and all(math.isfinite(t) and t > 0 for t in timings), timings
        assert "p95" in run.stdout and "p99" in run.stdout, run.stdout
        print("7 mesures GPU positives, deux centiles et une sortie de taille exacte")


if __name__ == "__main__":
    main()
