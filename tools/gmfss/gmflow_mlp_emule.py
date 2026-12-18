#!/usr/bin/env python3
"""Native GMFlow's MLP replayed as the C++ reads it, against ONNX Runtime (docs/engines.md).

The layers (ordered weights, ε) and their twelve uses (scale, layer, ONNX names of x, of the message and of the
output) come from gmflow_mlp_vide (tools/gmfss/gmflow_mlp), which calls the player's reader (onnx/gmflow_mlp.h) on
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

    cmake -S tools/gmfss/gmflow_mlp -B build/gmflow_mlp && cmake --build build/gmflow_mlp --target gmflow_mlp_vide
    build/gmflow_mlp/gmflow_mlp_vide paire_fp32.onnx mlp32
    build/gmflow_mlp/gmflow_mlp_vide gmfss_fortuna_union_pair.onnx mlp16
    python -I tools/gmfss/gmflow_mlp_emule.py --fp32 paire_fp32.onnx --fp16 gmfss_fortuna_union_pair.onnx \\
        --plan32 mlp32 --plan16 mlp16 [--width 1280 --height 768] [--work FOLDER] [--banc FOLDER]
    python -I tools/gmfss/gmflow_mlp_emule.py --fp16 gmfss_fortuna_union_pair.onnx --plan16 mlp16 \\
        --sous-graphe mlp_couche0.onnx

paire_fp32.onnx: the union pair exported in pure FP32 (gmflow_natif_emule.py --work FOLDER writes it; paire_s05 for
half flow). --banc FOLDER: the real inputs of the first pair (layers 0 and 5 at both scales) for gmflow_mlp_banc
--check. --sous-graphe: layer 0's MLP alone (inputs x and message [batch, tokens, 128] FP16, output out).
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

DEPOT = Path(__file__).resolve().parents[2]
VIDEO = DEPOT / "data/calibration/calibration.mkv"
INSTANTS = (15.0, 39.0, 69.0, 99.0)
FP16_MAX = 65504.0
INV_SQRT2 = 0.70710678118654752
ECHELLES = ("1/8", "1/4")
MORCEAU = 8192  # tokens emulated at once: everything after the GEMMs is per token, the split is exact


@dataclass
class Couche:
    eps: float
    w1: torch.Tensor  # [hidden][256]
    w2: torch.Tensor  # [128][hidden]
    gamma: torch.Tensor
    beta: torch.Tensor


@dataclass
class Plan:
    channels: int = 128
    hidden: int = 0
    couches: list = field(default_factory=list)
    emplois: list = field(default_factory=list)  # (scale, layer, source, message, output)


def lit_plan(prefixe: str) -> Plan:
    """The MLP dumped by gmflow_mlp_vide: PREFIX.txt and the float32 weights of PREFIX.bin."""
    poids = torch.from_numpy(np.fromfile(prefixe + ".bin", dtype="<f4").copy())
    p = Plan()
    for ligne in Path(prefixe + ".txt").read_text().splitlines():
        m = ligne.split()
        if m[0] in ("channels", "hidden"):
            setattr(p, m[0], int(m[1]))
        elif m[0] == "layer":
            a, b, c, d = (int(v) for v in m[3:7])
            h, ch = p.hidden, p.channels
            p.couches.append(Couche(float(m[2]), poids[a:b].view(h, 2 * ch), poids[b:c].view(ch, h),
                                    poids[c:d], poids[d : d + ch]))
        elif m[0] == "use":
            p.emplois.append((int(m[1]), int(m[2]), m[3], m[4], m[5]))
    return p


def f16(x: torch.Tensor) -> torch.Tensor:
    """An f32 value as a kernel writes it in FP16 (clamped to the largest finite, like to_half2)."""
    return x.clamp(-FP16_MAX, FP16_MAX).half().float()


def layernorm(o: torch.Tensor, c: Couche) -> torch.Tensor:
    """The kernel's LayerNorm, in f32: mean, then variance of the deviations."""
    moyenne = o.mean(-1, keepdim=True)
    d = o - moyenne
    return d * torch.rsqrt((d * d).mean(-1, keepdim=True) + c.eps) * c.gamma + c.beta


def par_morceaux(f, *entrees: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """f on chunks of MORCEAU tokens (the machine's memory), the outputs stitched back together."""
    parts = [f(*t) for t in zip(*(e.split(MORCEAU) for e in entrees))]
    return tuple(torch.cat(p) for p in zip(*parts))


def natif(c: Couche, x: torch.Tensor, m: torch.Tensor, arrondi: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """A layer with the kernel's roundings (rounding), or without any: (output, branch)."""
    if x.shape[0] > MORCEAU:
        return par_morceaux(lambda a, b: natif(c, a, b, arrondi), x, m)
    r = f16 if arrondi else (lambda v: v)
    xin = r(x)
    h = torch.cat([xin, r(m)], -1) @ r(c.w1).t()
    g = r(0.5 * h * (1.0 + torch.erf(h * INV_SQRT2)))
    branche = layernorm(g @ r(c.w2).t(), c)
    return r(xin + branche), branche


def facon_trt(c: Couche, x: torch.Tensor, m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A layer of the FP16 graph, each node output rounded to FP16, sums and statistics in f32."""
    if x.shape[0] > MORCEAU:
        return par_morceaux(lambda a, b: facon_trt(c, a, b), x, m)
    x16, w1, w2 = f16(x), f16(c.w1), f16(c.w2)
    h = f16(torch.cat([x16, f16(m)], -1) @ w1.t())
    e = f16(torch.erf(f16(h / f16(torch.tensor(math.sqrt(2.0))))))
    g = f16(f16(h * f16(e + 1.0)) * 0.5)
    branche = f16(layernorm(f16(g @ w2.t()), c))
    return f16(x16 + branche), branche


def ajoute_sorties(chemin: Path, noms: list[str]) -> bytes:
    """The pair with these intermediate tensors as outputs (f32)."""
    modele = onnx.load(str(chemin))
    connus = {o.name for o in modele.graph.output}
    for nom in noms:
        if nom not in connus:
            modele.graph.output.append(onnx.helper.make_tensor_value_info(nom, onnx.TensorProto.FLOAT, None))
            connus.add(nom)
    return modele.SerializeToString()


def branches(chemin: Path, plan: Plan) -> dict[str, str]:
    """The norm2 output of each use: the second input of the residual's Add."""
    sorties = {e[4] for e in plan.emplois}
    graphe = onnx.load(str(chemin), load_external_data=False).graph
    return {n.output[0]: n.input[1] for n in graphe.node if n.op_type == "Add" and n.output[0] in sorties}


def sous_graphe(paire16: Path, emploi: tuple, sortie: Path, renomme: bool) -> Path:
    """The MLP of a single use, extracted from the FP16 pair; renamed: inputs x, message and output out of shape
    [batch, tokens, 128] (for trtexec)."""
    if sortie.exists():
        return sortie
    _, _, source, message, out = emploi
    onnx.utils.extract_model(str(paire16), str(sortie), [source, message], [out])
    if renomme:
        modele = onnx.load(str(sortie))
        noms = {source: "x", message: "message", out: "out"}
        for n in modele.graph.node:
            n.input[:] = [noms.get(i, i) for i in n.input]
            n.output[:] = [noms.get(o, o) for o in n.output]
        for v in list(modele.graph.input) + list(modele.graph.output):
            v.name = noms[v.name]
            dims = v.type.tensor_type.shape.dim
            for d, nom in zip(dims, ("lot", "jetons")):
                d.ClearField("dim_value")
                d.dim_param = nom
        del modele.graph.value_info[:]
        onnx.checker.check_model(modele)
        onnx.save(modele, str(sortie))
    return sortie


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


def ecart(y: torch.Tensor, ref: torch.Tensor) -> dict:
    d = (y - ref).double()
    eqm = float((d * d).mean())
    crete = float(ref.abs().max())
    return {"max": float(d.abs().max()), "rel": math.sqrt(eqm) / max(float(ref.double().pow(2).mean().sqrt()), 1e-30),
            "psnr": 10 * math.log10(crete**2 / eqm) if eqm > 0 else float("inf")}


def ecrit_banc(dossier: Path, emploi: tuple, x: torch.Tensor, m: torch.Tensor, ref: torch.Tensor,
               sortie: torch.Tensor, lignes: list[str]):
    """A use's inputs for gmflow_mlp_banc --check: x, message, emulated output (FP16) and ground truth (f32)."""
    echelle, couche = emploi[0], emploi[1]
    prefixe = f"s{echelle}_c{couche}"
    for suffixe, t, dtype in ((".x.f16", x, np.float16), (".message.f16", m, np.float16),
                              (".ref.f32", ref, np.float32), (".natif.f16", sortie, np.float16)):
        t.numpy().astype(dtype).tofile(dossier / (prefixe + suffixe))
    lignes.append(f"{echelle} {couche} {x.shape[0]} {prefixe}")


def options(optimise: bool) -> ort.SessionOptions:
    """Without an arena: memory returned to the system between two passes (the machine shares it)."""
    so = ort.SessionOptions()
    so.enable_cpu_mem_arena = False
    if not optimise:
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return so


class Actuel:
    """Each layer's MLP under ONNX Runtime, extracted from the player's FP16 pair."""

    def __init__(self, paire16: Path, plan16: Plan, travail: Path):
        self.sessions = {}
        for e in plan16.emplois:
            if e[0] == 0:
                chemin = sous_graphe(paire16, e, travail / f"mlp16_couche{e[1]}.onnx", False)
                sess = ort.InferenceSession(str(chemin), options(True), providers=["CPUExecutionProvider"])
                self.sessions[e[1]] = (sess, e)

    def __call__(self, couche: int, x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        sess, e = self.sessions[couche]
        sorties = []
        for a, b in zip(x.split(MORCEAU), m.split(MORCEAU)):
            feeds = {e[2]: a[None].numpy().astype(np.float16), e[3]: b[None].numpy().astype(np.float16)}
            sorties.append(torch.from_numpy(sess.run(None, feeds)[0].astype(np.float32))[0])
        return torch.cat(sorties)


def mesure(args, plan32: Plan, plan16: Plan) -> dict:
    """The differences of each recipe, by (scale, output, recipe): the list of differences (pairs × layers)."""
    sorties_b = branches(args.fp32, plan32)
    noms = [n for e in plan32.emplois for n in (e[2], e[3], e[4], sorties_b[e[4]])]
    graphe = ajoute_sorties(args.fp32, noms)
    actuel = Actuel(args.fp16, plan16, args.work)
    cumul: dict[tuple, list] = {}
    lignes_banc: list[str] = []
    for k, instant in enumerate(INSTANTS):
        verite = ort.InferenceSession(graphe, options(False), providers=["CPUExecutionProvider"])
        valeurs = dict(zip(noms, verite.run(noms, {"frames": images(instant, args.width, args.height)})))
        del verite
        for e32, e16 in zip(plan32.emplois, plan16.emplois):
            x, m, ref = (torch.from_numpy(valeurs[n]).reshape(-1, plan32.channels) for n in e32[2:5])
            ref_b = torch.from_numpy(valeurs[sorties_b[e32[4]]]).reshape(-1, plan32.channels)
            c32, c16 = plan32.couches[e32[1]], plan16.couches[e16[1]]
            nat = natif(c16, x, m, True)
            act = actuel(e16[1], x, m)
            recettes = {"contrôle f32 (plan FP32)": natif(c32, x, m, False), "natif FP16": nat,
                        "actuel (ORT, paire FP16)": (act, act - f16(x)), "stockage FP16 de chaque nœud": facon_trt(c16, x, m)}
            for nom, (y, b) in recettes.items():
                cumul.setdefault((ECHELLES[e32[0]], "couche", nom), []).append(ecart(y, ref))
                cumul.setdefault((ECHELLES[e32[0]], "branche", nom), []).append(ecart(b, ref_b))
            if args.banc is not None and k == 0 and e32[1] in (0, 5):
                ecrit_banc(args.banc, e16, f16(x), f16(m), ref, nat[0], lignes_banc)
        del valeurs
        print(f"paire {instant:g} s faite", flush=True)
    if args.banc is not None:
        (args.banc / "banc.txt").write_text("\n".join(lignes_banc) + "\n")
    return cumul


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fp32", type=Path, help="la paire union exportée en FP32 pur")
    parser.add_argument("--fp16", type=Path, required=True, help="la paire FP16 du lecteur")
    parser.add_argument("--plan32", help="le MLP vidé de la paire FP32 (préfixe)")
    parser.add_argument("--plan16", required=True, help="le MLP vidé de la paire FP16 (préfixe)")
    parser.add_argument("--width", type=int, default=1280, help="largeur de la paire (multiple de 128)")
    parser.add_argument("--height", type=int, default=768, help="hauteur de la paire (multiple de 128)")
    parser.add_argument("--work", type=Path, default=Path("."), help="dossier des sous-graphes extraits")
    parser.add_argument("--banc", type=Path, help="écrire les entrées de gmflow_mlp_banc --check ici")
    parser.add_argument("--sous-graphe", type=Path, help="écrire le MLP de la couche 0 seul (trtexec) et finir")
    args = parser.parse_args()
    torch.set_grad_enabled(False)
    plan16 = lit_plan(args.plan16)
    if args.sous_graphe is not None:
        print(sous_graphe(args.fp16, plan16.emplois[0], args.sous_graphe, True))
        return
    if args.fp32 is None or args.plan32 is None:
        parser.error("--fp32 et --plan32 sont demandés pour l'émulation")
    args.work.mkdir(parents=True, exist_ok=True)
    if args.banc is not None:
        args.banc.mkdir(parents=True, exist_ok=True)
    cumul = mesure(args, lit_plan(args.plan32), plan16)
    print(f"\nMLP de GMFlow, paire {args.width}x{args.height}, {len(INSTANTS)} paires × 6 couches ; écarts au graphe FP32")
    print("| échelle | sortie | recette | pire max | relatif moyen | PSNR moyen / pire (dB) |\n|---|---|---|---|---|---|")
    for (echelle, sortie, nom), rows in cumul.items():
        ps = [r["psnr"] for r in rows]
        print(f"| {echelle} | {sortie} | {nom} | {max(r['max'] for r in rows):.3e} | "
              f"{sum(r['rel'] for r in rows) / len(rows):.3e} | {sum(ps) / len(ps):.1f} / {min(ps):.1f} |")


if __name__ == "__main__":
    main()
