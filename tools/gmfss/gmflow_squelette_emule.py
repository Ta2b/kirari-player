#!/usr/bin/env python3
"""Native GMFlow's CNN backbone replayed as the C++ reads it, against ONNX Runtime (docs/engines.md).

The plan (tensors, operations, statistics) and the weights come from gmflow_squelette_vide (tools/gmfss/
gmflow_squelette), which calls the player's reader (onnx/gmflow_native.h) on the ONNX pair. This script runs that
plan to the letter with the roundings of the kernels of nets/gmflow/backbone.cuh:
  - the FP16 image as is, its normalisation folded by the reader into the weights and bias of the 7 × 7, the
    pixels outside the image at the mean of their plane (pad), then the 7 × 7 unfolded in the order
    k = (dy · 7 + dx) · 3 + plane of the weights read ([cout][49][3]);
  - weights and inputs in FP16, sums in f32, bias added in f32, output rounded to FP16 (clamped to ±65504);
  - InstanceNorm: Σx and Σx² of the FP16 values written, mean = Σx/N, variance = Σx²/N - mean², then
    (x - mean) · 1/√(variance + ε) in f32 on read, Relu, FP16 rounding (convolution) or not (end of a block,
    which rounds relu(shortcut + block) once).
The f32 control does no rounding: on the plan read from the FP32 pair (with the graph's exact mean at the edge,
see pad_exact), it must return ONNX Runtime FP32 up to the order of the sums (indexing: ordered weights, taps,
order of the 7 × 7, image normalisation folded into its weights, reads, statistics, shortcuts, trident with shared
weights).

The references: the backbone's subgraph (from half0, half1 to the trident's two outputs) of the FP32 pair (the
ground truth) and of the player's FP16 pair run by ONNX Runtime on the CPU ("current"; this is not TensorRT:
lacking FP16 kernels on x86, ONNX Runtime computes in f32 between Casts it removes, that is FP16 weights and f32
activations, more accurate than TensorRT FP16 which writes each layer in FP16), on real anime image pairs
(data/calibration/calibration.mkv, two images 2/24 s apart).

    cmake -S tools/gmfss/gmflow_squelette -B build/gmflow_squelette && cmake --build build/gmflow_squelette
    build/gmflow_squelette/gmflow_squelette_vide paire_fp32.onnx plan32
    build/gmflow_squelette/gmflow_squelette_vide gmfss_fortuna_union_pair.onnx plan16
    python -I tools/gmfss/gmflow_squelette_emule.py --fp32 paire_fp32.onnx --fp16 gmfss_fortuna_union_pair.onnx \\
        --plan32 plan32 --plan16 plan16 [--width 640 --height 384]

paire_fp32.onnx: the union pair exported in pure FP32 (gmflow_natif_emule.py --work FOLDER writes it).
"""

from __future__ import annotations

import argparse
import math
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import onnx
import onnx.numpy_helper
import onnxruntime as ort
import torch
import torch.nn.functional as F

DEPOT = Path(__file__).resolve().parents[2]
VIDEO = DEPOT / "data/calibration/calibration.mkv"
INSTANTS = (15.0, 39.0, 69.0, 99.0)
QUART = "/flownet/backbone/trident_conv/Conv_output_0"
HUITIEME = "/flownet/backbone/trident_conv/Conv_1_output_0"
FP16_MAX = 65504.0


@dataclass
class Plan:
    image: int = 0
    quarter: int = -1
    eighth: int = -1
    stats: int = 0
    epsilon: float = 1e-5
    pad: list = field(default_factory=list)
    tensors: dict = field(default_factory=dict)  # id -> (level, channels)
    convs: dict = field(default_factory=dict)  # id -> (noyau, cin, cout, poids [cout][k²][cin], biais)
    ops: list = field(default_factory=list)


def lit_plan(prefixe: str) -> Plan:
    """The plan dumped by gmflow_squelette_vide: PREFIX.txt and the float32 weights of PREFIX.bin."""
    poids = np.fromfile(prefixe + ".bin", dtype="<f4")
    p = Plan()
    for ligne in Path(prefixe + ".txt").read_text().splitlines():
        m = ligne.split()
        if m[0] in ("image", "quarter", "eighth", "stats"):
            setattr(p, m[0], int(m[1]))
        elif m[0] == "epsilon":
            p.epsilon = float(m[1])
        elif m[0] == "pad":
            p.pad = [float(v) for v in m[1:]]
        elif m[0] == "tensor":
            p.tensors[int(m[1])] = (int(m[2]), int(m[3]))
        elif m[0] == "conv":
            k, cin, cout, a, b = (int(v) for v in m[2:])
            w = poids[a:b].reshape(cout, k * k, cin)
            p.convs[int(m[1])] = (k, cin, cout, torch.from_numpy(w.copy()), torch.from_numpy(poids[b : b + cout].copy()))
        elif m[0] == "op":
            p.ops.append((m[1], [int(v) for v in m[2:]]))
    return p


def f16(x: torch.Tensor) -> torch.Tensor:
    """An f32 value as a kernel writes it in FP16 (clamped to the largest finite, like to_half2)."""
    return x.clamp(-FP16_MAX, FP16_MAX).half().float()


class Emulation:
    """The plan run operation by operation; rounding: the kernels' FP16 roundings, otherwise everything in f32."""

    def __init__(self, plan: Plan, arrondi: bool):
        self.p = plan
        self.r = f16 if arrondi else (lambda x: x)
        self.t: dict[int, torch.Tensor] = {}
        self.s: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def norme(self, stats: int, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Mean and 1/√(variance + ε) per image and channel, in f32 like norm_of."""
        somme, carres = self.s[stats]
        inv = torch.tensor(1.0 / n, dtype=torch.float32)
        m = somme * inv
        var = (carres * inv - m * m).clamp_min(0)
        return m.view(*m.shape, 1, 1), torch.rsqrt(var + self.p.epsilon).view(*m.shape, 1, 1)

    def lit(self, tenseur: int, stats: int, relu: int) -> torch.Tensor:
        x = self.t[tenseur]
        if stats >= 0:
            m, r = self.norme(stats, x.shape[2] * x.shape[3])
            x = (x - m) * r
        return x.clamp_min(0) if relu else x

    def ecrit(self, out: int, y: torch.Tensor, stats: int):
        self.t[out] = y
        if stats >= 0:
            yd = y.double()
            self.s[stats] = (yd.sum((2, 3)).float(), (yd * yd).sum((2, 3)).float())

    def tige(self, conv: tuple, img: torch.Tensor) -> torch.Tensor:
        """The stride-2 7 × 7 on the image as is (the normalisation is in its weights and bias), the pixels
        outside the image at pad; unfolding k = (dy · 7 + dx) · 3 + plane, the order of the weights read."""
        k, _, cout, w, b = conv
        n, _, h, wd = img.shape
        x = torch.stack([F.pad(img[:, c], (k // 2,) * 4, value=self.p.pad[c]) for c in range(3)], 1)
        cols = F.unfold(x, (k, k), stride=2)  # [N, 3·49, L], plane first
        cols = cols.view(n, 3, k * k, -1).permute(0, 3, 2, 1).reshape(n, -1, k * k * 3)  # k = prise · 3 + plan
        y = cols.double() @ self.r(w.reshape(cout, k * k * 3)).double().t()
        y = (y.float() + b).permute(0, 2, 1).reshape(n, cout, h // 2, wd // 2)
        return self.r(y)

    def conv(self, conv: tuple, x: torch.Tensor, stride: int) -> torch.Tensor:
        k, cin, cout, w, b = conv
        poids = self.r(w).view(cout, k, k, cin).permute(0, 3, 1, 2)  # prise = ky · k + kx
        y = F.conv2d(self.r(x), poids.contiguous(), None, stride, k // 2)
        return self.r(y + b.view(1, -1, 1, 1))

    def __call__(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self.t = {self.p.image: images}
        for genre, a in self.p.ops:
            if genre == "conv":
                c, stride, tin, sin, rin, out, stats = a
                conv = self.p.convs[c]
                if conv[0] == 7:
                    y = self.tige(conv, self.t[tin])
                else:
                    y = self.conv(conv, self.lit(tin, sin, rin), stride)
                self.ecrit(out, y, stats)
            else:
                tin, sin, rin, tsk, ssk, rsk, out = a
                y = (self.lit(tin, sin, rin) + self.lit(tsk, ssk, rsk)).clamp_min(0)
                self.ecrit(out, self.r(y), -1)
        return self.t[self.p.quarter], self.t[self.p.eighth]


def pad_exact(plan: Plan, paire: Path) -> Plan:
    """The plan with, at the edge, the graph's exact mean (/flownet/Sub) instead of its FP16 rounding, and the
    7 × 7's bias redone for it: what remains of the difference from the FP32 graph is only the order of the sums.
    On the player's FP16 pair, the mean is already in FP16 and nothing changes."""
    graphe = onnx.load(str(paire))
    noeud = next(n for n in graphe.graph.node if n.name == "/flownet/Sub")
    valeurs = {n.output[0]: onnx.numpy_helper.to_array(n.attribute[0].t) for n in graphe.graph.node
               if n.op_type == "Constant" and n.attribute}
    valeurs.update({t.name: onnx.numpy_helper.to_array(t) for t in graphe.graph.initializer})
    moyenne = torch.from_numpy(valeurs[noeud.input[1]].astype(np.float64).reshape(3))
    k, cin, cout, w, b = plan.convs[0]
    b = b.double() - (w.double() * (moyenne - torch.tensor(plan.pad, dtype=torch.float64))).sum((1, 2))
    exact = Plan(**{**plan.__dict__, "convs": {**plan.convs, 0: (k, cin, cout, w, b.float())}})
    exact.pad = moyenne.tolist()
    return exact


def sous_graphe(chemin: Path, dossier: Path) -> Path:
    """The backbone alone (from half0, half1 to the trident's two outputs), extracted from the pair."""
    sortie = dossier / (chemin.stem + "_squelette.onnx")
    if not sortie.exists():
        onnx.utils.extract_model(str(chemin), str(sortie), ["half0", "half1"], [QUART, HUITIEME])
    return sortie


def images(instant: float, w: int, h: int) -> torch.Tensor:
    """Two images of the video 2/24 s apart, w × (16:9 height) padded by copying the edge, [2, 3, h, w]."""
    hu = w * 9 // 16
    out = []
    for t in (instant, instant + 2 / 24):
        raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t), "-i", str(VIDEO), "-frames:v", "1", "-vf",
                              f"scale={w}:{hu}:flags=area", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                             check=True, capture_output=True).stdout
        a = np.frombuffer(raw, np.uint8).reshape(hu, w, 3).astype(np.float32) / 255
        out.append(torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0))
    x = F.pad(torch.cat(out, 0), (0, 0, 0, h - hu), mode="replicate")
    return x.half().float()  # the player gives FP16 planes


def onnx_squelette(chemin: Path, x: torch.Tensor, dtype) -> tuple[torch.Tensor, torch.Tensor]:
    sess = ort.InferenceSession(str(chemin), providers=["CPUExecutionProvider"])
    feeds = {"half0": x[:1].numpy().astype(dtype), "half1": x[1:].numpy().astype(dtype)}
    q, e = sess.run(None, feeds)
    return torch.from_numpy(q.astype(np.float32)), torch.from_numpy(e.astype(np.float32))


def ecart(y: torch.Tensor, ref: torch.Tensor) -> dict:
    d = (y - ref).double()
    eqm = float((d * d).mean())
    crete = float(ref.abs().max())
    return {"max": float(d.abs().max()), "moy": float(d.abs().mean()),
            "rel": math.sqrt(eqm) / max(float(ref.double().pow(2).mean().sqrt()), 1e-30),
            "psnr": 10 * math.log10(crete**2 / eqm) if eqm > 0 else float("inf")}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fp32", type=Path, required=True, help="the union pair exported in pure FP32")
    parser.add_argument("--fp16", type=Path, required=True, help="the player's FP16 pair")
    parser.add_argument("--plan32", required=True, help="the dumped plan of the FP32 pair (prefix)")
    parser.add_argument("--plan16", required=True, help="the dumped plan of the FP16 pair (prefix)")
    parser.add_argument("--width", type=int, default=640, help="width of the GMFlow frames (multiple of 32)")
    parser.add_argument("--height", type=int, default=384, help="height of the GMFlow frames (multiple of 32)")
    parser.add_argument("--work", type=Path, default=Path("."), help="folder of the extracted subgraphs")
    args = parser.parse_args()
    torch.set_grad_enabled(False)
    args.work.mkdir(parents=True, exist_ok=True)
    g32, g16 = sous_graphe(args.fp32, args.work), sous_graphe(args.fp16, args.work)
    plan32, plan16 = lit_plan(args.plan32), lit_plan(args.plan16)
    controle, natif = Emulation(pad_exact(plan32, args.fp32), False), Emulation(plan16, True)
    print(f"GMFlow backbone, frames {args.width}x{args.height}; differences to the FP32 subgraph (ONNX Runtime)")
    print("| pair | output | recipe | max | mean | relative | PSNR (dB) |")
    cumul: dict[tuple, list] = {}
    for instant in INSTANTS:
        x = images(instant, args.width, args.height)
        verite = onnx_squelette(g32, x, np.float32)
        actuel = onnx_squelette(g16, x, np.float16)
        lignes = [("f32 check (FP32 plan)", controle(x)), ("current (ORT FP16)", actuel), ("native FP16", natif(x))]
        for nom, sorties in lignes:
            for echelle, y, ref in zip(("1/4", "1/8"), sorties, verite):
                e = ecart(y, ref)
                cumul.setdefault((nom, echelle), []).append(e)
                print(f"| {instant:g} s | {echelle} | {nom} | {e['max']:.3e} | {e['moy']:.3e} | {e['rel']:.3e} | "
                      f"{e['psnr']:.1f} |", flush=True)
    print("\nSummary (worst max, mean of the mean and relative differences, PSNR mean / worst):")
    print("| output | recipe | max | mean | relative | PSNR mean / worst |")
    for (nom, echelle), rows in cumul.items():
        ps = [r["psnr"] for r in rows]
        print(f"| {echelle} | {nom} | {max(r['max'] for r in rows):.3e} | "
              f"{sum(r['moy'] for r in rows) / len(rows):.3e} | {sum(r['rel'] for r in rows) / len(rows):.3e} | "
              f"{sum(ps) / len(ps):.1f} / {min(ps):.1f} |")


if __name__ == "__main__":
    main()
