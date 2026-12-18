#!/usr/bin/env python3
"""SPAN's tile check (--span-tiles-check) replayed on the processor: the output the tiles compose against a full
computation, frame by frame, on the decisions written by tuiles_rejeu --masques.

  build/tuiles_rejeu/tuiles_rejeu --diviseur 2 --masques MASKS < taches.tsv  # the player (default tiles)
  python3 -I tools/bench/qualite/tuiles_controle.py --dossier EXCERPT --masques MASKS \\
      --modele tools/upscale/models/2x_ArtCNN_C4F32_rgb_fp16.onnx [--diviseur 2] [--images 80] [--scintillement]

EXCERPT: a flux-carte folder (k.y, 8-bit flow lumas, and taches.tsv for the size). The 2× network (the player's
SPAN or any three-plane 2× network) upscales each luma, repeated over three planes. The composed output follows
the decisions: a computed tile takes the frame's full output there (a core tile is exactly that of a full
computation, kernels/spec/span_tiles.h); a reused tile keeps the output of the frame where it was last computed.
Differences like the tiles' gate: worst 16 × 16 block of the output (mean difference of the three planes, 8-bit
levels) and mean difference, for each frame reused whole (R) or by tiles (T); gate: worst block below 1 level,
and the mean difference of frames by tiles against that of whole reuses (the whole-frame reuse's tolerance).

--scintillement: the tiles' stability gate (docs/engines.md), which the PC cannot measure (the export, the only
output scintillement.py reads, never goes through tiles). The two sequences, computed whole and composed, are
measured like two exports by scintillement.run, the source being the upscaled luma and the flow the one the PC
exported (k.flux, nvof_dump --one-way: forward only, without the round-trip check; the "safe" mask stays that of
the source's alignment). Gate: no more flicker with the tiles, shot by shot.

Differences from the player: the flow luma (reduced by a factor D) instead of the working RGB, and another network
than SPAN if one is given. What counts is the difference of a reused output to that of a full computation, which
the difference of the inputs makes (slide, grain, drawing); the final check stays the PC's, on SPAN and the
working RGB.
"""
import argparse
import functools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

BLOCK = 16
TILE_W, TILE_H = 64, 16  # tile of native FP16 SPAN, working pixels (tuiles_rejeu, native_grid)


def frame_size(folder):
    with open(os.path.join(folder, "taches.tsv"), encoding="utf-8") as fh:
        width, height = fh.readline().split("\t")[:2]
    return int(width), int(height)


def gate(full, composed):
    """Worst block and mean difference, in levels."""
    err = np.abs(full - composed).mean(axis=0) * 255.0
    h, w = err.shape[0] // BLOCK * BLOCK, err.shape[1] // BLOCK * BLOCK
    blocks = err[:h, :w].reshape(h // BLOCK, BLOCK, w // BLOCK, BLOCK).mean(axis=(1, 3))
    return float(blocks.max()), float(err.mean())


def expand(mask, cols, rows, out_h, out_w, scale):
    """The tiles' mask (rows × cols) in output pixels; scale: output pixels per working pixel."""
    tw, th = round(TILE_W * scale), round(TILE_H * scale)
    big = np.repeat(np.repeat(mask.reshape(rows, cols).astype(bool), th, 0), tw, 1)
    return big[:out_h, :out_w]


def output_luma(img):
    """The luminance of an output with three equal planes (the repeated luma), in 8-bit levels."""
    return img.mean(axis=0) * 255.0


def control(args, net, keep=None):
    """The frame-by-frame differences; keep: two lists to store the luminance of each output, whole and
    composed, frame 0 included."""
    width, height = frame_size(args.dossier)
    work_w, work_h = width * args.diviseur, height * args.diviseur
    cols, rows = -(-(work_w // 2) // (TILE_W // 2)), -(-(work_h // 2) // (TILE_H // 2))

    def upscale(k):
        luma = np.fromfile(os.path.join(args.dossier, f"{k}.y"), np.uint8).reshape(height, width)
        return net.upscale(np.repeat((luma / 255.0)[None], 3, 0).astype(np.float32))

    composed = upscale(0)
    if keep is not None:
        keep[0].append(output_luma(composed))
        keep[1].append(output_luma(composed))
    scale = composed.shape[2] / work_w
    rows_out = []
    for k in range(1, args.images + 1):
        path = os.path.join(args.masques, f"{k}.coeur")
        if not os.path.exists(path):
            break
        mask = np.fromfile(path, np.uint8)
        if mask.size != cols * rows:
            raise SystemExit(f"{path} : {mask.size} tuiles, la grille en a {cols} × {rows}")
        full = upscale(k)
        sort = "C" if mask.all() else "R" if not mask.any() else "T"
        where = expand(mask, cols, rows, full.shape[1], full.shape[2], scale)
        composed[:, where] = full[:, where]
        if keep is not None:
            keep[0].append(output_luma(full))
            keep[1].append(output_luma(composed))
        worst, mean = gate(full, composed)
        rows_out.append((k, sort, int(mask.sum()), worst, mean))
        if args.detail:
            print(f"- image {k} {sort} : {mask.sum()} tuiles, pire bloc {worst:.2f}, écart moyen {mean:.4f}")
    return rows_out


def pc_flow(folder, k, size, out_size):
    """The flow of the pair (k, k + 1) exported from the PC (forward on k's grid, int16 S10.5, one vector per 4 × 4
    block), at the output size and in output pixels."""
    from recalage import scale

    (w, h), (out_w, out_h) = size, out_size
    cw, ch = -(-w // 4), -(-h // 4)
    v = np.fromfile(os.path.join(folder, f"{k}.flux"), np.int16, count=cw * ch * 2).astype(np.float32) / 32.0
    fwd = scale(v.reshape(ch, cw, 2).transpose(2, 0, 1), out_w, out_h, 4 * out_w // w)
    fwd[0] *= out_w / w
    fwd[1] *= out_h / h
    return fwd


def pc_flux(folder, size):
    """scintillement.run's flow provider: the batches follow each other and overlap by one frame."""
    from recalage import Aligned

    start = [0]

    def aligned(k, out_size):
        f = pc_flow(folder, k, size, out_size)
        # The forward flow leads from k to k + 1: each frame goes half of the way to the middle of the pair.
        return Aligned(-0.5 * f, 0.5 * f)

    def run(refs):
        out_size = (refs[0].shape[1], refs[0].shape[0])
        first = start[0]
        start[0] += len(refs) - 1
        return [functools.partial(aligned, first + i, out_size) for i in range(len(refs) - 1)]

    return run


def flicker(args, full, composed):
    """The flicker of both sequences, shot by shot (scintillement.run): the report, and true if the tiles flicker
    no more than the whole frame on any shot (within 1 %)."""
    import scintillement
    from recalage import scale

    width, height = frame_size(args.dossier)
    out_h, out_w = full[0].shape

    def refs():
        for k in range(len(full)):
            y = np.fromfile(os.path.join(args.dossier, f"{k}.y"), np.uint8).reshape(height, width)
            big = scale(y[None].astype(np.float32), out_w, out_h)[0]
            yield np.repeat(np.clip(np.rint(big), 0, 255).astype(np.uint8)[..., None], 3, axis=2)

    names = ["entières", "tuiles"]
    plans, count = scintillement.run(refs(), {"entières": full, "tuiles": composed},
                                     pc_flux(args.dossier, (width, height)))
    text = scintillement.markdown(plans, names, count, scintillement.verdict(plans, names[0], names[1]))
    worse = [p["plan"] for p in plans if p["scores"]["tuiles"] > 1.01 * p["scores"]["entières"]]
    text += f"\nPorte de stabilité : {'tenue' if not worse else 'manquée sur les plans ' + str(worse)}.\n"
    return text, not worse


def report(rows, name):
    print(f"## Contrôle des tuiles sur processeur ({name}, {len(rows)} images)")
    print("| sorte | images | pire bloc (max) | pire bloc (médiane) | écart moyen (max) | pire bloc ≥ 1 |")
    print("|---|---|---|---|---|---|")
    for sort, label in (("R", "reprise entière"), ("T", "par tuiles")):
        sel = [r for r in rows if r[1] == sort]
        if not sel:
            continue
        worst = np.array([r[3] for r in sel])
        mean = np.array([r[4] for r in sel])
        out = int(np.sum(worst >= 1.0))
        print(f"| {label} | {len(sel)} | {worst.max():.2f} | {np.median(worst):.2f} | {mean.max():.4f} | {out} |")
    print("\nPorte des tuiles : pire bloc sous 1 niveau ; écart moyen des tuiles face aux reprises entières (lot A).")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--dossier", required=True, help="un extrait de flux-carte (k.y, taches.tsv)")
    p.add_argument("--masques", required=True, help="les K.coeur de tuiles_rejeu --masques")
    p.add_argument("--modele", required=True, help="un réseau 2× à trois plans (SPAN, ArtCNN)")
    p.add_argument("--diviseur", type=int, default=2, help="pixels de travail par pixel des lumas")
    p.add_argument("--images", type=int, default=159)
    p.add_argument("--fournisseur", default="cpu", choices=("cpu", "cuda"))
    p.add_argument("--detail", action="store_true", help="une ligne par image")
    p.add_argument("--scintillement", action="store_true", help="la porte de stabilité, plan par plan")
    args = p.parse_args()
    import modeles

    net = modeles.Network(args.modele, reference=args.fournisseur == "cpu", provider=args.fournisseur)
    keep = ([], []) if args.scintillement else None
    report(control(args, net, keep), net.name)
    if keep is not None:
        text, held = flicker(args, *keep)
        print("\n## Scintillement\n\n" + text)
        if not held:
            sys.exit(1)


if __name__ == "__main__":
    main()
