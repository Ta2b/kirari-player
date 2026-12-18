#!/usr/bin/env python3
"""The attention layers of native GMFlow replayed as the C++ reads them, against ONNX Runtime (docs/engines.md).

The layers (weights, windows, shifts, mask, plan) come from gmflow_attention_empty (tools/gmfss/gmflow_attention),
which calls the player's reader (onnx/gmflow_attention_native.h) on the ONNX pair. This script runs a layer with
the roundings of the kernels of nets/gmflow/attention.cuh:
  - QKV GEMM: tokens and weights in FP16, sums in f32, q, k, v written in FP16 (clamped to ±65504); in
    cross-attention, k and v taken from the other half of the batch at the block's input;
  - window attention, tokens ordered as the kernel reads them (window (wy, wx), token t at ((wy · wh + t / ww + sh)
    mod H, (wx · ww + t mod ww + sw) mod W)), tiles of 64 keys in window order: S = q kᵀ in f32, factor and mask in
    base 2 (s · log2(e)/√d + mask · log2(e) between two regions), running maximum and sum in f32, P rounded to FP16
    before P · V (f32 sums), O · (1/l) rounded to FP16;
  - merge in FP16 with f32 sums, LayerNorm in f32 (mean, then variance of the deviations), residual in f32, one FP16
    write.
The f32 control does no rounding: on the layers read from the FP32 pair, it must return ONNX Runtime FP32 up to the
order of the sums (ordered weights, windows, shift, mask, cross target, residual). The "node by node" reference
rounds the output of each graph node to FP16 (q, k, v, scores, scores / √d with √d in FP16, mask, softmax, P · V,
merge, LayerNorm, sum), which is what an FP16 engine that fuses nothing would do.

Inputs and outputs of the layers: the FP32 pair run by ONNX Runtime (CPU) on real image pairs from
data/calibration/calibration.mkv (two images 2/24 s apart, 1280 × 720 padded to 768 like the chain: GMFlow on
640 × 384, windows of 40 × 24 = 960 tokens at the eighth and of 20 × 12 = 240 at the quarter). Each layer starts
from its FP32 input rounded to FP16 (what the native one would have stored) and is compared with its FP32 output:
self, the layer's output (source + LN); cross, the LN message the MLP reads.

    cmake -S tools/gmfss/gmflow_attention -B build/gmflow_attention && cmake --build build/gmflow_attention
    build/gmflow_attention/gmflow_attention_empty paire_fp32.onnx attn32
    build/gmflow_attention/gmflow_attention_empty gmfss_fortuna_union_pair.onnx attn16
    python -I tools/gmfss/gmflow_attention_emulate.py --fp32 paire_fp32.onnx --plan32 attn32 --plan16 attn16 \\
        [--pairs 4] [--dump FOLDER]

paire_fp32.onnx: the union pair exported in pure FP32 (gmflow_native_emulate.py --work FOLDER writes it). --dump
writes, for the bench's check (gmflow_attention_bench --check FOLDER), the FP16 input, the emulated FP16 output and
the FP32 output of each layer measured on the first pair, and their list in FOLDER/banc.txt ("échelle couche lot
hauteur largeur préfixe").
"""

from __future__ import annotations

import argparse
import math
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

REPO = Path(__file__).resolve().parents[2]
VIDEO = REPO / "data/calibration/calibration.mkv"
INSTANTS = (15.0, 39.0, 69.0, 99.0, 51.0, 81.0)
WIDTH, HEIGHT = 1280, 768  # the pair: GMFlow on 640 × 384
BLOCKS = (0, 1, 5)  # unshifted, shifted, the last one
FP16_MAX = 65504.0
LOG2E = 1.4426950408889634
TILE = 64


@dataclass
class Layer:
    cross: bool
    shifted: bool
    qkv: torch.Tensor  # [384, 128]
    fusion: torch.Tensor  # [128, 128]
    gamma: torch.Tensor
    beta: torch.Tensor


@dataclass
class Plan:
    scale: float = 0.0
    mask: float = 0.0
    epsilon: float = 0.0
    splits: tuple = (0, 0)
    layers: list = field(default_factory=list)


def read_plan(prefix: str) -> Plan:
    """The plan dumped by gmflow_attention_empty: PREFIX.txt and the float32 weights of PREFIX.bin."""
    weights = np.fromfile(prefix + ".bin", dtype="<f4")
    p = Plan()
    for line in Path(prefix + ".txt").read_text().splitlines():
        m = line.split()
        if m[0] in ("scale", "mask", "epsilon"):
            setattr(p, {"mask": "masque"}.get(m[0], m[0]), float(m[1]))
        elif m[0] == "splits":
            p.splits = (int(m[1]), int(m[2]))
        elif m[0] == "layer":
            a = int(m[4])
            t = [torch.from_numpy(weights[a + o : a + o + n].copy()) for o, n in ((0, 49152), (49152, 16384),
                                                                                  (65536, 128), (65664, 128))]
            p.layers.append(Layer(m[2] == "1", m[3] == "1", t[0].view(384, 128), t[1].view(128, 128), t[2], t[3]))
    return p


def f16(x: torch.Tensor) -> torch.Tensor:
    """An f32 value as a kernel writes it in FP16 (clamped to the largest finite, like to_half2)."""
    return x.clamp(-FP16_MAX, FP16_MAX).half().float()


def windows(h: int, w: int, s: int, shifted: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """The tokens of each window in the kernel's order (token_of): indices in the image [s², L] and regions."""
    wh, ww = h // s, w // s
    sh, sw = (wh // 2, ww // 2) if shifted else (0, 0)
    fen, t = np.arange(s * s), np.arange(wh * ww)
    yr = (fen // s)[:, None] * wh + (t // ww)[None, :]
    xr = (fen % s)[:, None] * ww + (t % ww)[None, :]
    indices = ((yr + sh) % h) * w + (xr + sw) % w
    regions = np.zeros_like(indices)
    if shifted:
        regions = ((yr >= h - wh).astype(int) + (yr >= h - sh)) * 3 + (xr >= w - ww) + (xr >= w - sw)
    return torch.from_numpy(indices), torch.from_numpy(regions)


def attention(q, k, v, regions, plan: Plan, rounded: bool) -> torch.Tensor:
    """Fused attention on windows [N, L, 128]: tiles of 64 keys, online softmax in base 2."""
    r = f16 if rounded else (lambda x: x)
    scale_, mask = plan.scale * LOG2E, plan.mask * LOG2E
    n, length, _ = q.shape
    m = torch.full((n, length, 1), -math.inf)
    total_sum = torch.zeros(n, length, 1)
    o = torch.zeros(n, length, q.shape[-1])
    for j in range(0, length, TILE):
        s = q @ k[:, j : j + TILE].transpose(1, 2)
        diff = (regions[:, :, None] != regions[:, None, j : j + TILE]).float()
        x = s * scale_ + diff * mask
        top = torch.maximum(m, x.amax(-1, keepdim=True))
        alpha = torch.exp2(m - top)
        p = torch.exp2(x - top)
        total_sum = total_sum * alpha + p.sum(-1, keepdim=True)
        o = o * alpha + r(p) @ v[:, j : j + TILE]
        m = top
    return r(o * (1.0 / total_sum))


def native_layer(c: Layer, plan: Plan, src: torch.Tensor, keys: torch.Tensor, h: int, w: int, s: int,
                  rounded: bool) -> torch.Tensor:
    """A layer like the kernels: src, keys [batch, h · w, 128] (already in the storage format); returns the output."""
    r = f16 if rounded else (lambda x: x)
    lot = src.shape[0]
    kv = torch.roll(keys, -(lot // 2), 0) if c.cross else keys  # batch b reads (b + batch/2) mod batch
    weights = r(c.qkv)
    q, k, v = (r(t @ weights[i * 128 : (i + 1) * 128].t()) for i, t in enumerate((src, kv, kv)))
    indices, regions = windows(h, w, s, c.shifted)
    taken = [t[:, indices.reshape(-1)].reshape(lot * s * s, -1, 128) for t in (q, k, v)]
    reg = regions.repeat(lot, 1)
    o = attention(*taken, reg, plan, rounded)
    y = o @ r(c.fusion).t()
    moy = y.mean(-1, keepdim=True)
    var = ((y - moy) ** 2).mean(-1, keepdim=True)
    y = (y - moy) * torch.rsqrt(var + plan.epsilon) * c.gamma + c.beta
    output = torch.empty_like(src)
    output[:, indices.reshape(-1)] = y.reshape(lot, -1, 128)
    return r(output if c.cross else output + src)


def layer_nodes(c: Layer, plan: Plan, src: torch.Tensor, keys: torch.Tensor, h: int, w: int,
                  s: int) -> torch.Tensor:
    """The FP16 graph node by node: each node output rounded to FP16 (softmax in f32 on FP16 scores)."""
    lot = src.shape[0]
    kv = torch.roll(keys, -(lot // 2), 0) if c.cross else keys
    weights = f16(c.qkv)
    q, k, v = (f16(t @ weights[i * 128 : (i + 1) * 128].t()) for i, t in enumerate((src, kv, kv)))
    indices, regions = windows(h, w, s, c.shifted)
    q, k, v = (t[:, indices.reshape(-1)].reshape(lot * s * s, -1, 128) for t in (q, k, v))
    reg = regions.repeat(lot, 1)
    scores = f16(f16(q @ k.transpose(1, 2)) / f16(torch.tensor(128.0**0.5)))
    if c.shifted:
        scores = f16(scores + (reg[:, :, None] != reg[:, None, :]).float() * f16(torch.tensor(plan.mask)))
    o = f16(f16(torch.softmax(scores, -1)) @ v)
    y = f16(o @ f16(c.fusion).t())
    y = f16(torch.nn.functional.layer_norm(y, (128,), c.gamma, c.beta, plan.epsilon))
    output = torch.empty_like(src)
    output[:, indices.reshape(-1)] = y.reshape(lot, -1, 128)
    return output if c.cross else f16(output + src)


def names(graph: onnx.ModelProto, scale_: int, block: int) -> dict:
    """The block's tensors at the scale: input x, output of the self, message of the cross."""
    sfx = "" if scale_ == 0 else "_1"
    readers: dict[str, list] = {}
    for n in graph.graph.node:
        for i in n.input:
            readers.setdefault(i, []).append(n)
    base = f"/flownet/transformer/layers.{block}/"
    ln_self = f"{base}self_attn/norm1{sfx}/LayerNormalization_output_0"
    ln_cross = f"{base}cross_attn_ffn/norm1{sfx}/LayerNormalization_output_0"
    add = next(n for n in readers[ln_self] if n.op_type == "Add")
    return {"x": add.input[0], "s": add.output[0], "m": ln_cross}


def images(instant: float) -> np.ndarray:
    """frames [1, 6, 768, 1280]: two images of the video 2/24 s apart, padded by copying the edge."""
    hu = WIDTH * 9 // 16
    out = []
    for t in (instant, instant + 2 / 24):
        raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t), "-i", str(VIDEO), "-frames:v", "1", "-vf",
                              f"scale={WIDTH}:{hu}:flags=area", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                             check=True, capture_output=True).stdout
        out.append(np.frombuffer(raw, np.uint8).reshape(hu, WIDTH, 3).astype(np.float32).transpose(2, 0, 1) / 255)
    x = np.concatenate(out, 0)[None]
    return np.pad(x, ((0, 0), (0, 0), (0, HEIGHT - hu), (0, 0)), mode="edge")


def gap(y: torch.Tensor, ref: torch.Tensor) -> dict:
    d = (y - ref).double()
    eqm = float((d * d).mean())
    peak = float(ref.abs().max())
    return {"max": float(d.abs().max()), "moy": float(d.abs().mean()),
            "rel": math.sqrt(eqm) / max(float(ref.double().pow(2).mean().sqrt()), 1e-30),
            "psnr": 10 * math.log10(peak**2 / eqm) if eqm > 0 else float("inf")}


def write(folder: Path, name: str, t: torch.Tensor, dtype) -> None:
    t.numpy().astype(dtype).tofile(folder / f"{name}.bin")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fp32", type=Path, required=True, help="the union pair exported in pure FP32")
    parser.add_argument("--plan32", required=True, help="the dumped layers of the FP32 pair (prefix)")
    parser.add_argument("--plan16", required=True, help="the dumped layers of the player's FP16 pair (prefix)")
    parser.add_argument("--pairs", type=int, default=4, help="pairs of calibration.mkv (6 at most)")
    parser.add_argument("--dump", type=Path, help="folder of the inputs and outputs for the bench (first pair)")
    args = parser.parse_args()
    torch.set_grad_enabled(False)
    plan32, plan16 = read_plan(args.plan32), read_plan(args.plan16)
    graph = onnx.load(str(args.fp32))
    tensors = {(e, b): names(graph, e, b) for e in (0, 1) for b in BLOCKS}
    outputs = sorted({v for d in tensors.values() for v in d.values()})
    graph.graph.output.extend(onnx.helper.make_tensor_value_info(n, onnx.TensorProto.FLOAT, None) for n in outputs)
    sess = ort.InferenceSession(graph.SerializeToString(), providers=["CPUExecutionProvider"])
    print(f"GMFlow attention, pair {WIDTH}x{HEIGHT} (GMFlow on 640x384); differences to ONNX Runtime FP32")
    print("| pair | scale | layer | recipe | max | mean | relative | PSNR (dB) |")
    cumulative: dict[tuple, list] = {}
    bench: list[str] = []
    for number, instant in enumerate(INSTANTS[: args.pairs]):
        values = dict(zip(outputs, sess.run(outputs, {"frames": images(instant)})))
        for (e, b), d in tensors.items():
            h, w = (48, 80) if e == 0 else (96, 160)
            s = plan16.splits[e]
            for cross in (False, True):
                i = 2 * b + int(cross)
                x, src = (torch.from_numpy(values[d[k]]) for k in ("x", "s" if cross else "x"))
                ref = torch.from_numpy(values[d["m" if cross else "s"]])
                lines = [("f32 check", native_layer(plan32.layers[i], plan32, src, x, h, w, s, False)),
                          ("node by node FP16", layer_nodes(plan16.layers[i], plan16, f16(src), f16(x), h, w, s)),
                          ("native FP16", native_layer(plan16.layers[i], plan16, f16(src), f16(x), h, w, s, True))]
                kind = f"{i} {'cross' if cross else 'self'}{' shifted' if plan16.layers[i].shifted else ''}"
                for name, y in lines:
                    r = gap(y, ref)
                    cumulative.setdefault((e, kind, name), []).append(r)
                    print(f"| {instant:g} s | 1/{8 if e == 0 else 4} | {kind} | {name} | {r['max']:.3e} | "
                          f"{r['moy']:.3e} | {r['rel']:.3e} | {r['psnr']:.1f} |", flush=True)
                if args.dump is not None and number == 0:
                    args.dump.mkdir(parents=True, exist_ok=True)
                    stem = f"e{e}_c{i}"
                    write(args.dump, stem + "_query", f16(src), np.float16)
                    write(args.dump, stem + "_keys", f16(x), np.float16)
                    write(args.dump, stem + "_natif", lines[2][1], np.float16)
                    write(args.dump, stem + "_ref", ref, np.float32)
                    bench.append(f"{e} {i} {src.shape[0]} {h} {w} {stem}")
    if args.dump is not None:
        (args.dump / "banc.txt").write_text("".join(line + "\n" for line in bench))
    print("\nSummary (worst max, mean of the mean and relative differences, PSNR mean / worst):")
    print("| scale | layer | recipe | max | mean | relative | PSNR mean / worst |")
    for (e, kind, name), rows in cumulative.items():
        ps = [r["psnr"] for r in rows]
        print(f"| 1/{8 if e == 0 else 4} | {kind} | {name} | {max(r['max'] for r in rows):.3e} | "
              f"{sum(r['moy'] for r in rows) / len(rows):.3e} | {sum(r['rel'] for r in rows) / len(rows):.3e} | "
              f"{sum(ps) / len(ps):.1f} / {min(ps):.1f} |")


if __name__ == "__main__":
    main()
