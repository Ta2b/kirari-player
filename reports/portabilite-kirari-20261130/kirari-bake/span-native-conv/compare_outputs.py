"""Comparer le port de convolution à son oracle scalaire et au noyau CUDA capturé."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "span-native-glue"))
from compare_gpu import data, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fixtures", "outputs", "shader", "report"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--stem", action="store_true")
    args = parser.parse_args()
    cases = []
    for case in ("dyadic", "real", "real-masked-band"):
        source = args.fixtures / case
        w, h, start, end, masked = struct.unpack("<5I", (source / "params.bin").read_bytes())
        shape = (h, w, 64)
        expected = data(source / "expected.f16", shape)
        seed = data(source / "seed.f16", shape)
        vk = data(args.outputs / f"{case}-vk.f16", shape)
        cuda = data(args.outputs / f"{case}-cuda.f16", shape)
        yy, xx = np.indices(shape[:2])
        active = (yy >= start) & (yy < end)
        if masked:
            tile_y = (yy - start if args.stem else yy) // 8
            tile = tile_y * ((w + 31) // 32) + xx // 32
            words = np.fromfile(source / "mask.u32", dtype="<u4")
            active &= (words[np.maximum(tile, 0) // 32] >> (tile % 32)) & 1 != 0
        row = {"case": case, "vulkan_vs_scalar": metrics(vk, expected),
               "cuda_vs_scalar": metrics(cuda, expected), "vulkan_vs_cuda_active": metrics(vk[active], cuda[active])}
        for label, output in (("cuda", cuda), ("vulkan", vk)):
            row[f"{label}_outside_active_unchanged"] = bool(
                np.array_equal(output[~active].view("<u2"), seed[~active].view("<u2")))
        cases.append(row)
    exact = all(c["vulkan_vs_scalar"]["different_words"] == 0 and c["vulkan_vs_scalar"]["finite"] and
                c["vulkan_outside_active_unchanged"] and c["cuda_outside_active_unchanged"] for c in cases)
    result = {"spirv_sha256": hashlib.sha256(args.shader.read_bytes()).hexdigest(),
              "scalar_exact": exact, "cases": cases}
    args.report.write_text(json.dumps(result, indent=2) + "\n")
    return int(not exact)


if __name__ == "__main__":
    raise SystemExit(main())
