#!/usr/bin/env python3
"""Oracle FP64 vectorisé et vérification par tranches pour des fixtures HWC réalistes."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

import fixture

ROOT = Path(__file__).resolve().parent
MAX_COUNT = 16_000_000
SHAPES = {"rife-encoder-hwc16-540p": (960, 540, 16),
          "rife-encoder-hwc16-270p": (480, 270, 16)}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def generate(root, width, height, channels):
    count, pixels = width * height * channels, width * height
    if min(width, height, channels) < 1 or channels > 64 or count > MAX_COUNT:
        raise ValueError("forme hors borne")
    root.mkdir(parents=True, exist_ok=False)
    rng = np.random.Generator(np.random.PCG64(0x9214F00D))

    def signal(shape, scale):
        return (rng.integers(-64, 65, size=shape, dtype=np.int16).astype(np.float32) / scale).astype("<f4")

    image = signal((height, width, channels), 32)
    flow = signal((height, width, 2), 16)
    weights = signal((channels, channels, 3, 3), 256 * channels)
    bias = signal((channels,), 128)
    gate = (((np.arange(pixels, dtype=np.int32) * 7 + 1) % 9) / 8).astype("<f4").reshape(height, width)
    flow[0, 0] = (-16, -16)
    flow[0, -1] = (16, -16)
    flow[-1, 0] = (-16, 16)
    flow[-1, -1] = (16, 16)
    sections = {"image": image, "flow": flow, "weights": weights, "bias": bias, "gate": gate}
    layout, offset = {}, 0
    with (root / "input.f32").open("wb") as f:
        for name, arr in sections.items():
            layout[name] = [offset, arr.size]
            offset += arr.size
            arr.tofile(f)
    np.array([width, height, channels, *(layout[k][0] for k in ("flow", "weights", "bias", "gate"))],
             dtype="<u4").tofile(root / "shape.u32")

    # FP64 oracle, neuf contractions indépendantes puis ajout du biais. Une tuile de 32 lignes borne
    # les temporaires. Les données dyadiques à C=16 excluent les changements d'ordre significatifs.
    x = image.astype(np.float64)
    padded = np.pad(x, ((1, 1), (1, 1), (0, 0)))
    w64 = weights.astype(np.float64)
    conv = np.broadcast_to(bias.astype(np.float64), x.shape).copy()
    warped = np.empty_like(conv)
    for y0 in range(0, height, 32):
        y1 = min(y0 + 32, height)
        for ky in range(3):
            for kx in range(3):
                conv[y0:y1] += padded[y0+ky:y1+ky, kx:kx+width] @ w64[:, :, ky, kx].T
        fl = flow[y0:y1].astype(np.float64)
        u = np.clip(np.arange(width)[None, :] + fl[..., 0], 0, width - 1)
        v = np.clip(np.arange(y0, y1)[:, None] + fl[..., 1], 0, height - 1)
        left, top = np.floor(u).astype(np.intp), np.floor(v).astype(np.intp)
        right, bottom = np.minimum(left + 1, width - 1), np.minimum(top + 1, height - 1)
        a, b = (u-left)[..., None], (v-top)[..., None]
        warped[y0:y1] = ((1-a)*(1-b)*x[top,left] + a*(1-b)*x[top,right] +
                         (1-a)*b*x[bottom,left] + a*b*x[bottom,right])
    gate64 = gate.astype(np.float64)[..., None]
    fused = gate64 * warped + (1-gate64) * np.where(conv >= 0, conv, conv/8)
    for op, arr in zip(fixture.OPS, (conv, warped, fused), strict=True):
        arr.astype("<f4").tofile(root / f"{op}.ref.f32")
    meta = {"shape": [height, width, channels], "count": count, "layout": layout,
            "atol": fixture.ATOL, "rtol": fixture.RTOL, "generator": "perf_fixture.py PCG64 NumPy FP64",
            "sha256": {n: sha(root/n) for n in ["input.f32", "shape.u32", *(f"{op}.ref.f32" for op in fixture.OPS)]}}
    (root / "manifest.json").write_text(json.dumps(meta, indent=2)+"\n")
    return meta


def check(root, output, selected=None):
    meta = json.loads((root/"manifest.json").read_text())
    if meta["atol"] != fixture.ATOL or meta["rtol"] != fixture.RTOL:
        raise ValueError("seuils différents")
    for n, digest in meta["sha256"].items():
        if sha(root/n) != digest:
            raise ValueError(f"fixture modifiée : {n}")
    records = {}
    for op in (selected,) if selected is not None else (*fixture.OPS, "split"):
        out = output/f"{op}.out.f32"
        if selected is None and op == "split" and not out.exists():
            continue
        ref = root/f"{'fused' if op == 'split' else op}.ref.f32"
        if out.stat().st_size != ref.stat().st_size or ref.stat().st_size != meta["count"]*4:
            raise ValueError(f"taille sortie incohérente : {op}")
        a, b = np.memmap(out, dtype="<f4", mode="r"), np.memmap(ref, dtype="<f4", mode="r")
        bad, max_abs = 0, 0.
        for i in range(0, len(a), 1_000_000):
            av, bv = a[i:i+1_000_000].astype(np.float64), b[i:i+1_000_000].astype(np.float64)
            err = np.abs(av-bv)
            bad += int(np.count_nonzero(~np.isfinite(av) | ~np.isfinite(bv) | (err > fixture.ATOL+fixture.RTOL*np.abs(bv))))
            if np.isfinite(err).any():
                max_abs = max(max_abs, float(np.max(err[np.isfinite(err)])))
        records[op] = {"pass": bad == 0, "bad": bad, "max_abs": max_abs}
    return {"ops": records, "pass": all(op["pass"] for op in records.values())}


def self_test():
    # Comparer l'oracle vectorisé au code Python non vectorisé, dans les deux domaines de bords.
    with tempfile.TemporaryDirectory() as temp:
        for shape in ((7, 5, 3), (1, 7, 2), (1, 1, 3)):
            root = Path(temp)/str(shape)
            meta = generate(root, *shape)
            packed = fixture.read_f32(root/"input.f32")
            chunks = {name: packed[start:start+length] for name, (start, length) in meta["layout"].items()}
            conv = fixture.convolve(chunks["image"], chunks["weights"], chunks["bias"], *shape)
            warp = fixture.warp(chunks["image"], chunks["flow"], *shape)
            fused = fixture.blend(conv, warp, chunks["gate"], shape[-1])
            for op, ref in zip(fixture.OPS, (conv,warp,fused), strict=True):
                np.testing.assert_allclose(np.fromfile(root/f"{op}.ref.f32", dtype="<f4"),
                                           np.array(ref, dtype=np.float32), atol=0, rtol=0)
    print("Oracles FP64 vectorisé/Python : 9 sorties bit-identiques")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate")
    gen.add_argument("directory", type=Path)
    gen.add_argument("shape", choices=SHAPES)
    chk = sub.add_parser("check")
    chk.add_argument("fixture", type=Path)
    chk.add_argument("outputs", type=Path)
    chk.add_argument("--op", choices=(*fixture.OPS, "split"))
    sub.add_parser("self-test")
    args = parser.parse_args()
    if args.command == "generate":
        result = generate(args.directory, *SHAPES[args.shape])
    elif args.command == "check":
        result = check(args.fixture, args.outputs, args.op)
    else:
        self_test()
        return
    print(json.dumps(result, indent=2))
    if args.command == "check" and not result["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
