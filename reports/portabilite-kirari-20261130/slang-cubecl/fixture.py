#!/usr/bin/env python3
"""Oracle indépendant : listes et sommes Python f64, flux binaires little endian f32/u32."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct

OPS = ("conv", "warp", "fused")
ATOL, RTOL = 1e-5, 2e-5


def convolve(image, weights, bias, width, height, channels):
    result = []
    for y in range(height):
        for x in range(width):
            ys = range(max(0, y - 1), min(height, y + 2))
            xs = range(max(0, x - 1), min(width, x + 2))
            for co in range(channels):
                terms = [image[(sy * width + sx) * channels + ci] *
                         weights[((co * channels + ci) * 3 + sy-y+1) * 3 + sx-x+1]
                         for sy in ys for sx in xs for ci in range(channels)]
                result.append(math.fsum([bias[co], *terms]))
    return result


def warp(image, flow, width, height, channels):
    result = []
    for pixel in range(width * height):
        y, x = divmod(pixel, width)
        u = min(width-1, max(0., x + flow[pixel*2]))
        v = min(height-1, max(0., y + flow[pixel*2+1]))
        left, top = math.floor(u), math.floor(v)
        right, bottom = min(left+1, width-1), min(top+1, height-1)
        a, b = u-left, v-top
        points = [(top, left, (1-a)*(1-b)), (top, right, a*(1-b)),
                  (bottom, left, (1-a)*b), (bottom, right, a*b)]
        for c in range(channels):
            result.append(math.fsum(image[(py*width+px)*channels+c]*k for py, px, k in points))
    return result


def blend(conv, warped, gate, channels):
    return [g*w + (1-g)*(v if v >= 0 else v/8)
            for i, (v, w) in enumerate(zip(conv, warped, strict=True))
            for g in (gate[i // channels],)]


def write_f32(path, values):
    path.write_bytes(struct.pack(f"<{len(values)}f", *values))


def read_f32(path):
    return [x[0] for x in struct.iter_unpack("<f", path.read_bytes())]


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate(root, width, height, channels, non_dyadic=False):
    pixels, count = width*height, width*height*channels
    if min(width, height, channels) < 1 or max(width, height) > 4096 or channels > 64:
        raise ValueError("Dimensions hors contrat de cette sonde")
    if count > 100_000:
        raise ValueError("Fixture d'oracle CPU volontairement bornée à 100 000 éléments")
    root.mkdir(parents=True, exist_ok=True)
    # LCG déterministe et données dyadiques exactement représentables en f32.
    state = 0x9214F00D

    def signal(n, scale):
        nonlocal state
        result = []
        for _ in range(n):
            state = (1664525 * state + 1013904223) & 0xFFFFFFFF
            result.append(((state >> 16) % 129 - 64) / scale)
        return result

    def f32(values):
        return [struct.unpack("<f", struct.pack("<f", x))[0] for x in values]

    image = f32(signal(count, 31 if non_dyadic else 32))
    flow = f32(signal(2*pixels, 17 if non_dyadic else 16))
    # Quatre bords explicites et cas de taille un, flot dans l'ordre dx, dy.
    for p, offset in ((0, (-16., -16.)), (width-1, (16., -16.)),
                      ((height-1)*width, (-16., 16.)), (pixels-1, (16., 16.))):
        flow[2*p:2*p+2] = offset
    weights = signal(9*channels*channels, (251 if non_dyadic else 256)*channels)
    # Les canaux impairs ne donnent pas des poids dyadiques : arrondir au flux stocké.
    weights = f32(weights)
    bias = f32(signal(channels, 127 if non_dyadic else 128))
    gate = f32([((i*7+1) % 10)/9 if non_dyadic else ((i*7+1) % 9)/8 for i in range(pixels)])
    data = []
    layout = {}
    for name, values in [("image", image), ("flow", flow), ("weights", weights), ("bias", bias), ("gate", gate)]:
        layout[name] = [len(data), len(values)]
        data.extend(values)
    write_f32(root / "input.f32", data)
    # Contrat d'ABI minimal : W,H,C suivis des quatre offsets des sections auxiliaires.
    root.joinpath("shape.u32").write_bytes(struct.pack("<7I", width, height, channels,
        layout["flow"][0], layout["weights"][0], layout["bias"][0], layout["gate"][0]))
    conv = convolve(image, weights, bias, width, height, channels)
    warped = warp(image, flow, width, height, channels)
    for op, values in zip(OPS, (conv, warped, blend(conv, warped, gate, channels)), strict=True):
        write_f32(root/f"{op}.ref.f32", values)
    meta = {"shape": [height, width, channels], "count": count, "layout": layout,
            "atol": ATOL, "rtol": RTOL,
            "sha256": {p.name: hash_file(p) for p in [root/"input.f32", root/"shape.u32",
                        *(root/f"{op}.ref.f32" for op in OPS)]}}
    (root/"manifest.json").write_text(json.dumps(meta, indent=2)+"\n")
    return meta


def check(reference, output):
    meta = json.loads((reference/"manifest.json").read_text())
    for name, expected in meta["sha256"].items():
        if hash_file(reference/name) != expected:
            raise ValueError(f"Fixture modifiée : {name}")
    records = {}
    for op in OPS:
        a, b = read_f32(reference/f"{op}.ref.f32"), read_f32(output/f"{op}.out.f32")
        if len(a) != len(b) or len(a) != meta["count"]:
            records[op] = {"pass": False, "reason": "taille incorrecte"}
            continue
        errors = [abs(x-y) for x, y in zip(a, b, strict=True) if math.isfinite(y)]
        bad = sum(not math.isfinite(y) or abs(x-y) > ATOL+RTOL*abs(x) for x, y in zip(a, b))
        records[op] = {"pass": bad == 0, "bad": bad, "max_abs": max(errors, default=None)}
    return {"ops": records, "pass": all(x["pass"] for x in records.values())}


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    gen = sub.add_parser("generate")
    gen.add_argument("dir", type=Path)
    gen.add_argument("width", type=int)
    gen.add_argument("height", type=int)
    gen.add_argument("channels", type=int)
    gen.add_argument("--non-dyadic", action="store_true", help="stress arrondis f32 non représentables en dyadique simple")
    chk = sub.add_parser("check")
    chk.add_argument("reference", type=Path)
    chk.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.mode == "generate":
        print(json.dumps(generate(args.dir, args.width, args.height, args.channels, args.non_dyadic), indent=2))
    else:
        result = check(args.reference, args.output)
        print(json.dumps(result, indent=2))
        raise SystemExit(not result["pass"])


if __name__ == "__main__":
    main()
