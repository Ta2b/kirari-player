#!/usr/bin/env python3
"""Costs of GMFlow (GMFSS's "pair" graph) operation by operation, and estimated times of the native one on an
RTX 4070 Ti (docs/engines.md).

    python3 tools/gmfss/gmflow_native_costs.py [--width 1280 --height 768] [--scale 1|0.5] [--floor] [--reuse] [--winograd]

The size is the pair's (filled planes: 1280x768 for 720p work); GMFlow runs on the half-size images (× scale at
half flow). FLOP: 2 per multiply-add, without channel padding. "Native" bytes: what the planned fused kernel reads
and writes (FP16, 2 bytes; FP8, 1 byte at the input of FP8 GEMMs). "Graph" bytes: what the unfused ONNX graph reads
and writes (score matrix, MLP hidden layer, windowing and shifts as copies), the order of magnitude of what
TensorRT must avoid. A kernel's estimated time: max(compute / (peak × efficiency), bytes / (bandwidth × 0.75)) +
4 µs of launch and tail.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

# RTX 4070 Ti (AD104, 60 SM, 2,61 GHz) : tensor cores, TFLOPS denses.
PEAK_RATE = {"fp16-f32": 80.0, "fp16-f16": 160.0, "fp8-f32": 160.0, "fp8-f16": 320.0}
BAND = 504.0  # Go/s
PEAK_FP32_SCALAR = 40.0  # Tflop/s, assuming the same frequency as the Tensor Cores
# Assumed efficiencies: convolutions of the nets/rife/native.cuh family, CUTLASS-style GEMM (SPAN FP8: 76 to
# 83 % of peak in f32), fused attention (FlashAttention-2 holds 50 to 70 % on Ampere; a head of 128, short
# windows: caution).
EFFICIENCY = {"conv": 0.50, "gemm": 0.70, "attn": 0.40, "mem": 1.0}
LAUNCH_US = 4.0


@dataclass
class Op:
    block: str
    name: str
    flop: float
    native: float  # octets
    graph: float  # octets
    kind_: str  # conv, gemm, attn, mem
    times: int = 1
    wino_flop: float = 0.0
    wino_transform: float = 0.0


def conv(block, name, n, cin, cout, oh, ow, k, ih=None, iw=None, times=1):
    ih, iw = ih or oh, iw or ow
    flop = 2.0 * n * oh * ow * cout * cin * k * k
    nbytes = 2.0 * n * (ih * iw * cin + oh * ow * cout)
    op = Op(block, name, flop, nbytes, nbytes, "conv", times)
    if k == 3 and (ih, iw) == (oh, ow):
        tiles = n * ((oh + 1) // 2) * ((ow + 1) // 2)
        op.wino_flop = 2.0 * tiles * 16 * cin * cout
        op.wino_transform = tiles * (32 * cin + 24 * cout)
    return op


def backbone(w, h, *, decimated=False, reuse=False):
    """CNNEncoder on both images (batch 2); an InstanceNorm adds a re-read of an output (statistics in the epilogue
    natively; separate passes in the graph)."""
    n, ops = 1 if reuse else 2, []
    h2, w2, h4, w4, h8, w8 = h // 2, w // 2, h // 4, w // 4, h // 8, w // 8
    ops.append(conv("backbone", "conv1 7x7/2 3->64", n, 3, 64, h2, w2, 7, h, w))
    for i in range(2):
        ops.append(conv("backbone", f"layer1.{i} 2 x conv 3x3 64->64", n, 64, 64, h2, w2, 3, times=2))
    ops.append(conv("backbone", "layer2.0 conv1 3x3/2 64->96", n, 64, 96, h4, w4, 3, h2, w2))
    ops.append(conv("backbone", "layer2.0 ds 1x1/2 64->96", n, 64, 96, h4, w4, 1, h2, w2))
    ops.append(conv("backbone", "layer2 3 x conv 3x3 96->96", n, 96, 96, h4, w4, 3, times=3))
    ops.append(conv("backbone", "layer3.0 conv1 3x3 96->128", n, 96, 128, h4, w4, 3))
    ops.append(conv("backbone", "layer3.0 ds 1x1 96->128", n, 96, 128, h4, w4, 1))
    ops.append(conv("backbone", "layer3 3 x conv 3x3 128->128", n, 128, 128, h4, w4, 3, times=3))
    ops.append(conv("backbone", "conv2 1x1 128->128", n, 128, 128, h4, w4, 1))
    ops.append(conv("backbone", "trident 3x3 /1", n, 128, 128, h4, w4, 3))
    if decimated:
        traffic = 2 * 2 * h8 * w8 * 128 * 2  # two images, FP16 read and write
        ops.append(Op("backbone", "trident /2 by decimating the /1", 0, traffic, traffic, "mem"))
    else:
        ops.append(conv("backbone", "trident 3x3 /2", n, 128, 128, h8, w8, 3, h4, w4))
    # Block ends (norms, sum, Relu): 6 blocks, 3 tensors read and 1 written; graph norms: 2 passes.
    end = 2.0 * n * (h2 * w2 * 64 * 2 + h4 * w4 * 96 * 2 + h4 * w4 * 128 * 2) * 4
    ops.append(Op("backbone", "block ends and InstanceNorm", 0, end, end * 2, "mem"))
    return ops


def transformer(block, tokens, window, times=6):
    """A TransformerBlock: self (QKV, attention, merge + LayerNorm + residual), cross (same + fused 256 -> 1024 ->
    128 MLP, LayerNorm, residual). tokens: all the tokens of the batch (2 or 4 maps)."""
    t = 2.0 * tokens * 128  # a token tensor in FP16
    ops = []
    for layer in ("self", "cross"):
        ops.append(Op(block, f"{layer}: QKV (GEMM 128->384)", 2.0 * tokens * 128 * 384, 4 * t, 4 * t, "gemm", times))
        # Attention: S = QKᵀ and P·V; native: Q, K, V read, fused output (128x128 + LayerNorm) written.
        flop = 2 * 2.0 * tokens * window * 128 + 2.0 * tokens * 128 * 128
        scores = 2.0 * tokens * window  # an FP16 score matrix
        graph = 3 * t + 4 * scores + 2 * t + 6 * t  # scores written, softmax read and written, read again;
                                                     # windows, roll
        ops.append(Op(block, f"{layer}: windowed attention + fusion + LN", flop, 4 * t + (t if layer == "self" else 0),
                      graph, "attn", times))
    hidden = 2.0 * tokens * 1024
    ops.append(Op(block, "cross: fused MLP 256->1024->128 + LN + residual", 2.0 * tokens * (256 * 1024 + 1024 * 128),
                  3 * t, 4 * t + 2 * hidden + 2 * t, "gemm", times))
    return ops


def global_ones(l, c=128):
    """Bidirectional global matching and global propagation at 1/8: softmax fused on key tiles, S recomputed for
    the second direction; v = coordinates or flow (2 channels) in f32 on the CUDA cores."""
    t = 2.0 * l * c
    corr = 2 * (2.0 * l * l * c)  # two passes (rows, then columns)
    prop = 2 * (2.0 * l * l * c)  # deux cartes, k = k_proj(q_proj(f))
    corr_graph = 4.0 * l * l * 2 * 3  # FP16 correlation: written, transposed, softmax read and written
    return [
        Op("1/8", "global matching (2 directions)", corr, 2 * t * 2, 2 * t + corr_graph, "attn"),
        Op("1/8", "propagation: q, k (GEMM 128->256)", 2.0 * 2 * l * c * 256, 2 * t + 4 * t, 6 * t, "gemm"),
        Op("1/8", "global propagation (2 maps)", prop, 2 * 2 * t, 4 * t + corr_graph, "attn"),
    ]


def tails(w4, h4):
    l, t = w4 * h4, 2.0 * w4 * h4 * 128
    up = conv("1/4", "upsampler conv 3x3 130->256", 2, 130, 256, h4, w4, 3)
    up.native = 2.0 * 2 * l * (144 + 256)
    up1 = conv("1/4", "upsampler conv 1x1 256->144 + softmax 9 + somme convexe", 2, 256, 144, h4, w4, 1)
    up1.native = 2.0 * 2 * l * 256 + 4.0 * 2 * 16 * l * 2
    up1.graph = up1.native + 2.0 * 2 * l * 144 * 4 + 4.0 * 2 * l * 9 * 2 * 3
    return [
        Op("1/4", "warp of f1 by the ×2 flow", 0, 2 * 2 * t, 2 * 2 * t, "mem"),
        Op("1/4", "local matching r = 4 (81 neighbours)", 2.0 * 2 * l * 81 * 128, 2 * 2 * t, 2 * 2 * t + 4.0 * 2 * l * 81 * 3,
           "attn"),
        Op("1/4", "local 3x3 propagation (q, k + window)", 2.0 * 2 * l * 128 * 256 + 2.0 * 2 * l * 9 * 128,
           2 * t + 4 * t, 2 * t + 4 * t + 2.0 * 2 * l * 128 * 9 * 2, "gemm"),
        up,
        up1,
    ]


def operations(w, h, *, decimated=False, reuse=False):
    """GMFlow on a w × h image (the pair's half image, × scale)."""
    w8, h8, w4, h4 = w // 8, h // 8, w // 4, h // 4
    ops = backbone(w, h, decimated=decimated, reuse=reuse)
    ops += transformer("1/8 transformer (6 blocks)", 2 * w8 * h8, (w8 // 2) * (h8 // 2))
    ops += global_ones(w8 * h8)
    ops += transformer("1/4 transformer (6 blocks)", 4 * w4 * h4, (w4 // 8) * (h4 // 8))
    ops += tails(w4, h4)
    return ops


def precision(op, recipe):
    """The operation's tensor core peak according to the native recipe."""
    # The attention stays in FP16 with f32 sums (S and the softmax) in all three recipes.
    if op.kind_ == "attn":
        return PEAK_RATE["fp16-f32"]
    if recipe == "fp16-acc16":
        return PEAK_RATE["fp16-f16"]
    if recipe == "fp8-gemm" and op.kind_ == "gemm" and "transformer" in op.block:
        return PEAK_RATE["fp8-f32"]
    return PEAK_RATE["fp16-f32"]


def time_us(op, recipe, *, floor=False, winograd=False):
    nbytes = op.native * (0.75 if recipe.startswith("fp8") and op.kind_ == "gemm" and "transformer" in op.block else 1)
    flop = op.wino_flop if winograd and op.wino_flop else op.flop
    factor = 1.0 if floor else EFFICIENCY[op.kind_]
    compute = flop / (precision(op, recipe) * factor * 1e6)
    scalar = op.wino_transform / (PEAK_FP32_SCALAR * 1e6) if winograd else 0.0
    memory = nbytes / (BAND * (1.0 if floor else 0.75) * 1e3)
    return op.times * (max(compute, scalar, memory) + (0.0 if floor else LAUNCH_US))


def time_us_fast(op, *, floor=False, winograd=False):
    """QKV and five MLPs of the quarter with FP16 sums, the rest following the FP32 model."""
    fp32 = time_us(op, "fp16", floor=floor, winograd=winograd)
    if not op.block.startswith("1/4 transformer") or op.kind_ != "gemm":
        return fp32
    fp16 = time_us(op, "fp16-acc16", floor=floor, winograd=winograd)
    return (5 * fp16 + fp32) / 6 if "MLP" in op.name else fp16


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--width", type=int, default=1280, help="width of the pair (padded planes)")
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--scale", type=float, choices=(1.0, 0.5), default=1.0)
    parser.add_argument("--floor", action="store_true",
                        help="ideal hardware throughputs and decimated trident, without launch margin")
    parser.add_argument("--reuse", action="store_true", help="CNN compute for the new frame only")
    parser.add_argument("--winograd", action="store_true",
                        help="F(2×2, 3×3) in the stride-1 convolutions, transforms in cache")
    parser.add_argument("--fast", action="store_true",
                        help="also shows the mixed-sums model of the fast GMFlow option")
    args = parser.parse_args()
    w, h = int(args.width // 2 * args.scale), int(args.height // 2 * args.scale)
    ops = operations(w, h, decimated=args.floor or args.reuse, reuse=args.reuse)
    recipes = ("fp16", "fp16-acc16", "fp8-gemm")
    print(f"GMFlow on {w}x{h} (pair {args.width}x{args.height}, scale {args.scale})\n")
    if args.floor or args.reuse or args.winograd:
        print("Scenario " + ", ".join(("optimistic floor" if args.floor else "modelled time",
                                       "CNN reused" if args.reuse else "full recompute",
                                       "Winograd F(2×2)" if args.winograd else "direct convolutions")) + "\n")
    print("| Block | Operation | × | GFLOP | MB native | MB graph | µs fp16 | µs acc16 | µs fp8 |")
    print("|---|---|---|---|---|---|---|---|---|")
    tot = {"flop": 0.0, "natif": 0.0, "graphe": 0.0, **{r: 0.0 for r in recipes}}
    by_block: dict[str, list[float]] = {}
    for op in ops:
        t = [time_us(op, r, floor=args.floor, winograd=args.winograd) for r in recipes]
        flop = op.wino_flop if args.winograd and op.wino_flop else op.flop
        print(f"| {op.block} | {op.name} | {op.times} | {flop * op.times / 1e9:.2f} | {op.native * op.times / 1e6:.1f} | "
              f"{op.graph * op.times / 1e6:.1f} | " + " | ".join(f"{x:.0f}" for x in t) + " |")
        tot["flop"] += flop * op.times
        tot["natif"] += op.native * op.times
        tot["graphe"] += op.graph * op.times
        b = by_block.setdefault(op.block, [0.0, 0.0] + [0.0] * len(recipes))
        b[0] += flop * op.times
        b[1] += op.native * op.times
        for i, r in enumerate(recipes):
            tot[r] += t[i]
            b[2 + i] += t[i]
    print(f"| **total** | | | **{tot['flop'] / 1e9:.1f}** | **{tot['natif'] / 1e6:.0f}** | **{tot['graphe'] / 1e6:.0f}** | "
          + " | ".join(f"**{tot[r] / 1e3:.2f} ms**" for r in recipes) + " |")
    print("\n| Block | GFLOP | MB native | ms fp16 | ms acc16 | ms fp8 |\n|---|---|---|---|---|---|")
    for block, v in by_block.items():
        print(f"| {block} | {v[0] / 1e9:.1f} | {v[1] / 1e6:.0f} | " + " | ".join(f"{x / 1e3:.2f}" for x in v[2:]) + " |")
    if args.fast:
        total = sum(time_us_fast(op, floor=args.floor, winograd=args.winograd) for op in ops) / 1000
        print(f"\nFast GMFlow · {total:.3f} ms")
        if args.floor:
            print(f"At 90 % of this floor · {total / .90:.3f} ms")


if __name__ == "__main__":
    main()
