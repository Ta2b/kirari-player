#!/usr/bin/env python3
"""Native GMFlow's MLP replayed as the C++ reads it, against ONNX Runtime (docs/engines.md).

The layers (ordered weights, ε) and their twelve uses (scale, layer, ONNX names of x, of the message and of the
output) come from gmflow_mlp_empty (tools/gmfss/gmflow_mlp), which calls the player's reader (onnx/gmflow_mlp.h) on
the ONNX pair. The FP32 pair runs under ONNX Runtime on real image pairs (data/calibration/calibration.mkv, two
images 2/24 s apart), returning, for each use, x, the message and the layer's output (after the residual) and the
branch (norm2): the ground truth. On these inputs:
  - f32 control: the plan read from the FP32 pair without any rounding, f32 inputs. Must return the graph up to the
    order of the sums (indexing: W1 [hidden][x then message], W2 [128][hidden], GELU, LayerNorm, residual);
  - native FP16: the kernel's roundings (nets/gmflow/mlp.cuh) on the plan of the FP16 pair: x and message in FP16,
    weights in FP16, H = X · W1 summed in f32, exact GELU in f32 rounded to FP16 (the A fragments), O = H · W2
    summed in f32, LayerNorm in f32 (mean, then variance of the deviations), residual in f32, one FP16 rounding;
  - current: the subgraph of the same MLP in the player's FP16 pair, under ONNX Runtime (CPU: FP16 weights, f32
    compute; this is not TensorRT);
  - FP16 storage of each node (TensorRT FP16 style): each output of the FP16 graph rounded to FP16 (MatMul, Div by
    the FP16 √2, Erf, Add, Mul, Mul, MatMul, LayerNorm, Add), sums in f32.
Differences from the ground truth, on the layer's output (what the next stage reads) and on the branch (what the
MLP adds, at its own scale): PSNR on the reference's peak and relative difference √MSE / √(mean of squares), mean
over the pairs and the six layers, and the worst.

    cmake -S tools/gmfss/gmflow_mlp -B build/gmflow_mlp && cmake --build build/gmflow_mlp --target gmflow_mlp_empty
    build/gmflow_mlp/gmflow_mlp_empty paire_fp32.onnx mlp32
    build/gmflow_mlp/gmflow_mlp_empty gmfss_fortuna_union_pair.onnx mlp16
    python -I tools/gmfss/gmflow_mlp_emulate.py --fp32 paire_fp32.onnx --fp16 gmfss_fortuna_union_pair.onnx \\
        --plan32 mlp32 --plan16 mlp16 [--width 1280 --height 768] [--work FOLDER] [--bench FOLDER]
    python -I tools/gmfss/gmflow_mlp_emulate.py --fp16 gmfss_fortuna_union_pair.onnx --plan16 mlp16 \\
        --subgraph mlp_couche0.onnx

paire_fp32.onnx: the union pair exported in pure FP32 (gmflow_native_emulate.py --work FOLDER writes it; paire_s05 for
half flow). --bench FOLDER: the real inputs of the first pair (layers 0 and 5 at both scales) for gmflow_mlp_bench
--check. --subgraph: layer 0's MLP alone (inputs x and message [batch, tokens, 128] FP16, output out).
"""

from __future__ import annotations

import argparse
import math
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import onnx
import onnx.helper
import onnx.utils
import onnxruntime as ort
import torch

REPO = Path(__file__).resolve().parents[2]
VIDEO = REPO / "data/calibration/calibration.mkv"
INSTANTS = (15.0, 39.0, 69.0, 99.0)
FP16_MAX = 65504.0
INV_SQRT2 = 0.70710678118654752
SCALES = ("1/8", "1/4")
CHUNK = 8192  # tokens emulated at once: everything after the GEMMs is per token, the split is exact


@dataclass
class Layer:
    eps: float
    w1: torch.Tensor  # [hidden][256]
    w2: torch.Tensor  # [128][hidden]
    gamma: torch.Tensor
    beta: torch.Tensor


@dataclass
class Plan:
    channels: int = 128
    hidden: int = 0
    layers: list = field(default_factory=list)
    uses: list = field(default_factory=list)  # (scale, layer, source, message, output)


def read_plan(prefix: str) -> Plan:
    """The MLP dumped by gmflow_mlp_empty: PREFIX.txt and the float32 weights of PREFIX.bin."""
    weights = torch.from_numpy(np.fromfile(prefix + ".bin", dtype="<f4").copy())
    p = Plan()
    for line in Path(prefix + ".txt").read_text().splitlines():
        m = line.split()
        if m[0] in ("channels", "hidden"):
            setattr(p, m[0], int(m[1]))
        elif m[0] == "layer":
            a, b, c, d = (int(v) for v in m[3:7])
            h, ch = p.hidden, p.channels
            p.layers.append(Layer(float(m[2]), weights[a:b].view(h, 2 * ch), weights[b:c].view(ch, h),
                                    weights[c:d], weights[d : d + ch]))
        elif m[0] == "use":
            p.uses.append((int(m[1]), int(m[2]), m[3], m[4], m[5]))
    return p


def f16(x: torch.Tensor) -> torch.Tensor:
    """An f32 value as a kernel writes it in FP16 (clamped to the largest finite, like to_half2)."""
    return x.clamp(-FP16_MAX, FP16_MAX).half().float()


def layernorm(o: torch.Tensor, c: Layer) -> torch.Tensor:
    """The kernel's LayerNorm, in f32: mean, then variance of the deviations."""
    mean = o.mean(-1, keepdim=True)
    d = o - mean
    return d * torch.rsqrt((d * d).mean(-1, keepdim=True) + c.eps) * c.gamma + c.beta


def by_chunks(f, *inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """f on chunks of MORCEAU tokens (the machine's memory), the outputs stitched back together."""
    parts = [f(*t) for t in zip(*(e.split(CHUNK) for e in inputs))]
    return tuple(torch.cat(p) for p in zip(*parts))


def native(c: Layer, x: torch.Tensor, m: torch.Tensor, rounded: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """A layer with the kernel's roundings (rounding), or without any: (output, branch)."""
    if x.shape[0] > CHUNK:
        return by_chunks(lambda a, b: native(c, a, b, rounded), x, m)
    r = f16 if rounded else (lambda v: v)
    xin = r(x)
    h = torch.cat([xin, r(m)], -1) @ r(c.w1).t()
    g = r(0.5 * h * (1.0 + torch.erf(h * INV_SQRT2)))
    branch = layernorm(g @ r(c.w2).t(), c)
    return r(xin + branch), branch


def trt_style(c: Layer, x: torch.Tensor, m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A layer of the FP16 graph, each node output rounded to FP16, sums and statistics in f32."""
    if x.shape[0] > CHUNK:
        return by_chunks(lambda a, b: trt_style(c, a, b), x, m)
    x16, w1, w2 = f16(x), f16(c.w1), f16(c.w2)
    h = f16(torch.cat([x16, f16(m)], -1) @ w1.t())
    e = f16(torch.erf(f16(h / f16(torch.tensor(math.sqrt(2.0))))))
    g = f16(f16(h * f16(e + 1.0)) * 0.5)
    branch = f16(layernorm(f16(g @ w2.t()), c))
    return f16(x16 + branch), branch


def add_outputs(file_path: Path, names: list[str]) -> bytes:
    """The pair with these intermediate tensors as outputs (f32)."""
    model = onnx.load(str(file_path))
    known = {o.name for o in model.graph.output}
    for name in names:
        if name not in known:
            model.graph.output.append(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None))
            known.add(name)
    return model.SerializeToString()


def branches(file_path: Path, plan: Plan) -> dict[str, str]:
    """The norm2 output of each use: the second input of the residual's Add."""
    outputs = {e[4] for e in plan.uses}
    graph = onnx.load(str(file_path), load_external_data=False).graph
    return {n.output[0]: n.input[1] for n in graph.node if n.op_type == "Add" and n.output[0] in outputs}


def subgraph(paire16: Path, use: tuple, output: Path, renamed: bool) -> Path:
    """The MLP of a single use, extracted from the FP16 pair; renamed: inputs x, message and output out of shape
    [batch, tokens, 128] (for trtexec)."""
    if output.exists():
        return output
    _, _, source, message, out = use
    onnx.utils.extract_model(str(paire16), str(output), [source, message], [out])
    if renamed:
        model = onnx.load(str(output))
        names = {source: "x", message: "message", out: "out"}
        for n in model.graph.node:
            n.input[:] = [names.get(i, i) for i in n.input]
            n.output[:] = [names.get(o, o) for o in n.output]
        for v in list(model.graph.input) + list(model.graph.output):
            v.name = names[v.name]
            dims = v.type.tensor_type.shape.dim
            for d, name in zip(dims, ("lot", "jetons")):
                d.ClearField("dim_value")
                d.dim_param = name
        del model.graph.value_info[:]
        onnx.checker.check_model(model)
        onnx.save(model, str(output))
    return output


def images(instant: float, w: int, h: int) -> np.ndarray:
    """frames [1, 6, h, w]: two images of the video 2/24 s apart, w × (16:9 height) padded by copying the edge like
    gmfss_frames, rounded to FP16 like the planes the player gives."""
    hu = w * 9 // 16
    plans = []
    for t in (instant, instant + 2 / 24):
        raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t), "-i", str(VIDEO), "-frames:v", "1", "-vf",
                              f"scale={w}:{hu}:flags=area", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                             check=True, capture_output=True).stdout
        a = np.frombuffer(raw, np.uint8).reshape(hu, w, 3).astype(np.float32) / 255
        plans.append(np.pad(a.transpose(2, 0, 1), ((0, 0), (0, h - hu), (0, 0)), mode="edge"))
    return np.concatenate(plans, 0)[None].astype(np.float16).astype(np.float32)


def gap(y: torch.Tensor, ref: torch.Tensor) -> dict:
    d = (y - ref).double()
    eqm = float((d * d).mean())
    peak = float(ref.abs().max())
    return {"max": float(d.abs().max()), "rel": math.sqrt(eqm) / max(float(ref.double().pow(2).mean().sqrt()), 1e-30),
            "psnr": 10 * math.log10(peak**2 / eqm) if eqm > 0 else float("inf")}


def write_bench(folder: Path, use: tuple, x: torch.Tensor, m: torch.Tensor, ref: torch.Tensor,
               output: torch.Tensor, lines: list[str]):
    """A use's inputs for gmflow_mlp_bench --check: x, message, emulated output (FP16) and ground truth (f32)."""
    scale_, layer = use[0], use[1]
    prefix = f"s{scale_}_c{layer}"
    for suffix, t, dtype in ((".x.f16", x, np.float16), (".message.f16", m, np.float16),
                              (".ref.f32", ref, np.float32), (".natif.f16", output, np.float16)):
        t.numpy().astype(dtype).tofile(folder / (prefix + suffix))
    lines.append(f"{scale_} {layer} {x.shape[0]} {prefix}")


def options(optimized: bool) -> ort.SessionOptions:
    """Without an arena: memory returned to the system between two passes (the machine shares it)."""
    so = ort.SessionOptions()
    so.enable_cpu_mem_arena = False
    if not optimized:
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return so


class Current:
    """Each layer's MLP under ONNX Runtime, extracted from the player's FP16 pair."""

    def __init__(self, paire16: Path, plan16: Plan, work: Path):
        self.sessions = {}
        for e in plan16.uses:
            if e[0] == 0:
                file_path = subgraph(paire16, e, work / f"mlp16_couche{e[1]}.onnx", False)
                sess = ort.InferenceSession(str(file_path), options(True), providers=["CPUExecutionProvider"])
                self.sessions[e[1]] = (sess, e)

    def __call__(self, layer: int, x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        sess, e = self.sessions[layer]
        outputs = []
        for a, b in zip(x.split(CHUNK), m.split(CHUNK)):
            feeds = {e[2]: a[None].numpy().astype(np.float16), e[3]: b[None].numpy().astype(np.float16)}
            outputs.append(torch.from_numpy(sess.run(None, feeds)[0].astype(np.float32))[0])
        return torch.cat(outputs)


def measure(args, plan32: Plan, plan16: Plan) -> dict:
    """The differences of each recipe, by (scale, output, recipe): the list of differences (pairs × layers)."""
    outputs_b = branches(args.fp32, plan32)
    names = [n for e in plan32.uses for n in (e[2], e[3], e[4], outputs_b[e[4]])]
    graph = add_outputs(args.fp32, names)
    current = Current(args.fp16, plan16, args.work)
    cumulative: dict[tuple, list] = {}
    bench_lines: list[str] = []
    for k, instant in enumerate(INSTANTS):
        truth = ort.InferenceSession(graph, options(False), providers=["CPUExecutionProvider"])
        values = dict(zip(names, truth.run(names, {"frames": images(instant, args.width, args.height)})))
        del truth
        for e32, e16 in zip(plan32.uses, plan16.uses):
            x, m, ref = (torch.from_numpy(values[n]).reshape(-1, plan32.channels) for n in e32[2:5])
            ref_b = torch.from_numpy(values[outputs_b[e32[4]]]).reshape(-1, plan32.channels)
            c32, c16 = plan32.layers[e32[1]], plan16.layers[e16[1]]
            nat = native(c16, x, m, True)
            act = current(e16[1], x, m)
            recipes = {"f32 check (FP32 plan)": native(c32, x, m, False), "native FP16": nat,
                        "current (ORT, FP16 pair)": (act, act - f16(x)), "FP16 storage of each node": trt_style(c16, x, m)}
            for name, (y, b) in recipes.items():
                cumulative.setdefault((SCALES[e32[0]], "layer", name), []).append(gap(y, ref))
                cumulative.setdefault((SCALES[e32[0]], "branch", name), []).append(gap(b, ref_b))
            if args.bench is not None and k == 0 and e32[1] in (0, 5):
                write_bench(args.bench, e16, f16(x), f16(m), ref, nat[0], bench_lines)
        del values
        print(f"pair {instant:g} s done", flush=True)
    if args.bench is not None:
        (args.bench / "banc.txt").write_text("\n".join(bench_lines) + "\n")
    return cumulative


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fp32", type=Path, help="the union pair exported in pure FP32")
    parser.add_argument("--fp16", type=Path, required=True, help="the player's FP16 pair")
    parser.add_argument("--plan32", help="the dumped MLP of the FP32 pair (prefix)")
    parser.add_argument("--plan16", required=True, help="the dumped MLP of the FP16 pair (prefix)")
    parser.add_argument("--width", type=int, default=1280, help="width of the pair (multiple of 128)")
    parser.add_argument("--height", type=int, default=768, help="height of the pair (multiple of 128)")
    parser.add_argument("--work", type=Path, default=Path("."), help="folder of the extracted subgraphs")
    parser.add_argument("--bench", type=Path, help="write the inputs of gmflow_mlp_bench --check here")
    parser.add_argument("--subgraph", type=Path, help="write the MLP of layer 0 alone (trtexec) and stop")
    args = parser.parse_args()
    torch.set_grad_enabled(False)
    plan16 = read_plan(args.plan16)
    if args.subgraph is not None:
        print(subgraph(args.fp16, plan16.uses[0], args.subgraph, True))
        return
    if args.fp32 is None or args.plan32 is None:
        parser.error("--fp32 and --plan32 are required for the emulation")
    args.work.mkdir(parents=True, exist_ok=True)
    if args.bench is not None:
        args.bench.mkdir(parents=True, exist_ok=True)
    cumulative = measure(args, read_plan(args.plan32), plan16)
    print(f"\nGMFlow MLP, pair {args.width}x{args.height}, {len(INSTANTS)} pairs × 6 layers; differences to the FP32 graph")
    print("| scale | output | recipe | worst max | mean relative | PSNR mean / worst (dB) |\n|---|---|---|---|---|---|")
    for (scale_, output, name), rows in cumulative.items():
        ps = [r["psnr"] for r in rows]
        print(f"| {scale_} | {output} | {name} | {max(r['max'] for r in rows):.3e} | "
              f"{sum(r['rel'] for r in rows) / len(rows):.3e} | {sum(ps) / len(ps):.1f} / {min(ps):.1f} |")


if __name__ == "__main__":
    main()
