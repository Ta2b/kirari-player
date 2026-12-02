#!/usr/bin/env python3
"""M9 (ADR 0017 §11 C, docs/decisions.md) : quelle part de l'image un agrandissement simple rend-il comme SPAN ?

  aplats.py --model SPAN.onnx VIDEO [VIDEO...] [--frames 24] [--work 540] [--tile 32]

Pour des images réparties sur chaque vidéo, réduites à la hauteur de travail (comme la chaîne, réduction
bicubique de ffmpeg), on compare par tuiles de --tile pixels de sortie :
  - SPAN ×2 (le réseau ONNX, sur le processeur) ;
  - Catmull-Rom ×2 (ce qu'une passe de shader ferait).
Une tuile « tient » si son pire écart sur les trois canaux, en codes 8 bits, reste sous le seuil.

Puis un masque bon marché, calculé sur l'entrée seule comme le ferait le lecteur : l'étendue de luma de la
tuile d'entrée, halo compris (max − min, en codes). On cherche le seuil d'étendue le plus large dont les tuiles
tiennent à 99 % : la part de l'image qu'un tel masque enverrait au chemin simple sans erreur visible.

Sortie : par vidéo puis en tout, la part des tuiles qui tiennent à chaque seuil d'écart, et pour le masque, la
couverture (part de l'image envoyée au chemin simple) et sa justesse.
"""
import argparse
import subprocess
import sys

import numpy as np
import onnxruntime as ort

GAPS = (1, 2, 4, 8)  # seuils de pire écart, en codes 8 bits
RANGES = (0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32)  # seuils d'étendue de luma du masque, en codes
HALO = 4  # pixels d'entrée autour de la tuile vus par le masque


def duration(video):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", video],
                         capture_output=True, text=True, check=True).stdout
    return float(out.strip())


def frame_at(video, at, work):
    """Une image RVB 8 bits à la hauteur de travail (largeur paire, rapport gardé)."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{at:.3f}", "-i", video, "-frames:v", "1",
                          "-vf", f"scale=-2:{work}:flags=bicubic", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    width = len(raw) // (work * 3)
    return np.frombuffer(raw, np.uint8).reshape(work, width, 3)


def catmull_rom_x2(img):
    """Agrandissement ×2 séparable, Catmull-Rom, bords répétés ; img en float [0, 1], H × W × 3."""
    # Échantillons de sortie aux phases 0,25 et 0,75 entre deux pixels d'entrée (centres alignés).
    def weights(t):
        return np.array([(-t ** 3 + 2 * t ** 2 - t) / 2, (3 * t ** 3 - 5 * t ** 2 + 2) / 2,
                         (-3 * t ** 3 + 4 * t ** 2 + t) / 2, (t ** 3 - t ** 2) / 2])

    def axis(a, ax):
        p = np.pad(a, [(2, 2) if i == ax else (0, 0) for i in range(a.ndim)], mode="edge")
        n = a.shape[ax]
        taps = [np.take(p, range(k, k + n), axis=ax) for k in range(5)]  # x−2 … x+2
        w_lo, w_hi = weights(0.75), weights(0.25)
        lo = sum(w * t for w, t in zip(w_lo, taps[0:4]))  # entre x−1 et x, à 0,75 de x−1
        hi = sum(w * t for w, t in zip(w_hi, taps[1:5]))  # entre x et x+1, à 0,25 de x
        out = np.stack([lo, hi], axis=ax + 1)
        shape = list(a.shape)
        shape[ax] *= 2
        return out.reshape(shape)

    return axis(axis(img, 0), 1)


def span_x2(session, img):
    x = img.transpose(2, 0, 1)[None].astype(np.float16)
    y = session.run(None, {session.get_inputs()[0].name: x})[0][0].astype(np.float32)
    return y.transpose(1, 2, 0)


def tiles(a, size):
    """Les tuiles size × size (bords coupés) : (nty, ntx, size, size, …)."""
    h, w = a.shape[0] // size * size, a.shape[1] // size * size
    t = a[:h, :w].reshape(h // size, size, w // size, size, *a.shape[2:])
    return t.swapaxes(1, 2)


def luma_range(img, tile_in):
    """Étendue de luma (codes) de chaque tuile d'entrée, halo de HALO pixels compris."""
    y = (img[..., 0] * 0.2126 + img[..., 1] * 0.7152 + img[..., 2] * 0.0722) * 255.0
    p = np.pad(y, HALO, mode="edge")
    nty, ntx = img.shape[0] // tile_in, img.shape[1] // tile_in
    out = np.empty((nty, ntx), np.float32)
    span = tile_in + 2 * HALO
    for j in range(nty):
        for i in range(ntx):
            block = p[j * tile_in:j * tile_in + span, i * tile_in:i * tile_in + span]
            out[j, i] = block.max() - block.min()
    return out


def measure(session, video, frames, work, tile):
    gaps, ranges = [], []
    length = duration(video)
    for k in range(frames):
        at = length * (k + 0.5) / frames
        img = frame_at(video, at, work).astype(np.float32) / 255.0
        ref = np.clip(span_x2(session, img), 0.0, 1.0) * 255.0
        cheap = np.clip(catmull_rom_x2(img), 0.0, 1.0) * 255.0
        gap = tiles(np.abs(ref - cheap), tile).max(axis=(2, 3, 4))
        rng = luma_range(img, tile // 2)[:gap.shape[0], :gap.shape[1]]
        gaps.append(gap.ravel())
        ranges.append(rng.ravel())
        print(f"  {at:7.1f} s : {np.mean(gap <= 4) * 100:5.1f} % des tuiles à 4 codes ou moins", file=sys.stderr)
    return np.concatenate(gaps), np.concatenate(ranges)


def report(name, gap, rng):
    print(f"\n{name} : {gap.size} tuiles")
    print("  tiennent (pire écart ≤ seuil) : " +
          " · ".join(f"{g} code{'s' if g > 1 else ''} {np.mean(gap <= g) * 100:.1f} %" for g in GAPS))
    print("  masque d'étendue de luma (halo compris) : couverture, puis part des tuiles couvertes qui tiennent")
    for r in RANGES:
        covered = rng <= r
        if not covered.any():
            continue
        held = " · ".join(f"≤{g} : {np.mean(gap[covered] <= g) * 100:.1f} %" for g in GAPS)
        print(f"    étendue ≤ {r:2d} : {np.mean(covered) * 100:5.1f} % de l'image ; {held}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("videos", nargs="+")
    parser.add_argument("--model", required=True, help="SPAN ×2 en ONNX (entrée NCHW RVB [0, 1])")
    parser.add_argument("--frames", type=int, default=24)
    parser.add_argument("--work", type=int, default=540, help="hauteur de travail (entrée de SPAN)")
    parser.add_argument("--tile", type=int, default=32, help="taille des tuiles, en pixels de sortie")
    args = parser.parse_args()
    session = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    all_gap, all_rng = [], []
    for video in args.videos:
        print(video, file=sys.stderr)
        gap, rng = measure(session, video, args.frames, args.work, args.tile)
        report(video, gap, rng)
        all_gap.append(gap)
        all_rng.append(rng)
    if len(args.videos) > 1:
        report("En tout", np.concatenate(all_gap), np.concatenate(all_rng))


if __name__ == "__main__":
    main()
