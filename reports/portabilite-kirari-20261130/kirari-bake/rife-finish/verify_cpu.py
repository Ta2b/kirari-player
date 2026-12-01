"""Rejeu C++ Slang de la finition mouvement face à un oracle NumPy FP32."""

import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def reference(accumulated, delta):
    """Désentrelace Z selon les quatre pixels du groupe et arrondit les deux sorties."""
    _, height, width = accumulated.shape
    accumulated = accumulated.astype(np.float16).astype(np.float32)
    delta = delta.astype(np.float16).astype(np.float32)
    lifted = delta[:20].reshape(5, 2, 2, height // 2, width // 2)
    lifted = lifted.transpose(0, 3, 1, 4, 2).reshape(5, height, width)
    with np.errstate(over="ignore"):
        mask = 1.0 / (1.0 + np.exp(-lifted[4]))
    return (accumulated + lifted[:4]).astype("<f2"), mask.astype("<f2")


def packed(logical, cstep, pack):
    channels, height, width = logical.shape
    result = np.full((channels // pack, cstep, pack), 313.0, dtype=logical.dtype)
    result[:, :height * width, :] = logical.reshape(
        channels // pack, pack, height * width
    ).transpose(0, 2, 1)
    return result


def compare(replay, scratch, name, params, x, y, acc, delta):
    width, height, _, _, flow_cstep, *_ = params
    case = scratch / name
    case.mkdir()
    param_file = case / "params.bin"
    param_file.write_bytes(struct.pack("<9I", *params))
    for label, item in (("x", x), ("y", y)):
        if not isinstance(item, Path):
            item.tofile(case / label)
    x_path = x if isinstance(x, Path) else case / "x"
    y_path = y if isinstance(y, Path) else case / "y"
    flow_path, mask_path = case / "flow.f16", case / "mask.f16"
    subprocess.run([replay, param_file, x_path, y_path, flow_path, mask_path],
                   check=True, timeout=30)
    flows = np.fromfile(flow_path, dtype="<f2").reshape(4, flow_cstep)
    mask = np.fromfile(mask_path, dtype="<f2").reshape(height, width)
    plane = height * width
    actual_flow = flows[:, :plane].reshape(4, height, width)

    expected_flow, expected_mask = reference(acc, delta)
    flow_diff = actual_flow.view("<u2") != expected_flow.view("<u2")
    mask_steps = np.abs(mask.view("<u2").astype(np.int32) - expected_mask.view("<u2"))
    if (flow_diff.any() or mask_steps.max() > 1 or not np.isfinite(actual_flow).all()
            or not np.isfinite(mask).all() or not (flows[:, plane:] == np.float16(-123)).all()):
        raise RuntimeError(f"Frontière ou précision réfutée : {name}")
    return {
        "case": name, "params": list(params), "flow_values": int(expected_flow.size),
        "flow_words_different": int(flow_diff.sum()), "mask_values": int(expected_mask.size),
        "mask_words_different": int(np.count_nonzero(mask_steps)),
        "mask_max_half_ulp": int(mask_steps.max()),
        "flow_sha256": sha(flow_path), "mask_sha256": sha(mask_path),
    }


def synthetic(replays, scratch):
    width, height = 34, 10
    plane = width * height
    block = plane // 4
    rng = np.random.default_rng(42)
    x = rng.uniform(-5, 5, size=(28, height, width)).astype(np.float32)
    y = rng.normal(0, 4, size=(52, height // 2, width // 2)).astype(np.float32)
    y[16:20, 0, 0] = [-25.0, -0.0009765625, 0.0009765625, 25.0]
    cases = []
    for x_bits, y_bits in replays:
        accum_src = x.astype(f"<f{x_bits // 8}")
        delta_src = y.astype(f"<f{y_bits // 8}")
        for pack in (1, 4):
            params = (width, height, plane + 7, block + 3, plane + 11, 0, 0, pack, pack)
            name = f"synthetic-x{x_bits}-y{y_bits}-pack{pack}"
            cases.append(compare(replays[x_bits, y_bits], scratch, name, params,
                                 packed(accum_src, plane + 7, pack), packed(delta_src, block + 3, pack),
                                 x[24:], y))
    for x_pitch in (4, 32):
        pad = np.full((height, width, x_pitch), 319., dtype="<f2")
        if x_pitch == 4:
            pad[:, :, :] = x[24:].transpose(1, 2, 0)
        else:
            pad[:, :, :28] = x.transpose(1, 2, 0)
        y_interleaved = np.full((height // 2, width // 2, 56), 323., dtype="<f2")
        y_interleaved[:, :, :52] = y.transpose(1, 2, 0)
        params = (width, height, 0, 0, plane + 11, x_pitch, 56, 1, 1)
        cases.append(compare(replays[16, 16], scratch, f"synthetic-xpitch{x_pitch}-ypitch56",
                             params, pad, y_interleaved, x[24:], y))
    return cases


def archive(replay, scratch, directory):
    width, height = 1920, 1088
    plane = width * height
    expected_x = [
        "62d511ec6607ebf371dc4883da5c1488f1d9353527a5f4bad4aa6959937a29b5",
        "56d8778fcade90e90da3dbf0561a5f5c9b8c5a316e422b1bbf3977bde3629e4c",
    ]
    expected_y = [
        "03a77773da196d8a428fe4028eb02347bd3655c8098e3bfa7fcc963ad66323ae",
        "28a9b2bd9d295d5332a74164bcc9142ad1a3d8bbe0ecea2c5c16b2a048255b6a",
    ]
    results = []
    for i, (x_sha, y_sha) in enumerate(zip(expected_x, expected_y, strict=True)):
        pair = directory / f"pair-{i}"
        x = pair / "input.f16"
        y, = (pair / "baseline").glob("*.raw")
        if sha(x) != x_sha or sha(y) != y_sha:
            raise ValueError(f"Octets de la capture B4 modifiés : {pair}")
        x_physical = np.memmap(x, mode="r", dtype="<f2", shape=(height, width, 32))
        y_physical = np.memmap(y, mode="r", dtype="<f2", shape=(height // 2, width // 2, 56))
        params = (width, height, 0, 0, plane, 32, 56, 1, 1)
        result = compare(replay, scratch, f"archive-B4-pair-{i}", params, x, y,
                         x_physical[:, :, 24:28].transpose(2, 0, 1),
                         y_physical[:, :, :52].transpose(2, 0, 1))
        result["input_fp16_sha256"], result["block4_output_fp16_sha256"] = x_sha, y_sha
        results.append(result)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("compiled", type=Path)
    parser.add_argument("archive", type=Path, help="lot3-rife425-bloc4-trt115-tuner-20261128")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    replays = {(x, y): (args.compiled / f"cpu-x{x}-y{y}/replay").resolve()
               for x in (16, 32) for y in (16, 32)}
    with tempfile.TemporaryDirectory(prefix="rife-finish-cpu-") as work:
        scratch = Path(work)
        rows = synthetic(replays, scratch)
        rows.extend(archive(replays[16, 16], scratch, args.archive))
    proof = {"provider": "CPU", "numpy": np.__version__, "spv_execution": False, "cases": rows}
    args.output.write_text(json.dumps(proof, indent=2) + "\n")


if __name__ == "__main__":
    main()
