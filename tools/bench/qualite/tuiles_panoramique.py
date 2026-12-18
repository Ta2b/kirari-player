#!/usr/bin/env python3
"""SPAN tiles under a slow pan (docs/engines.md): is the camera real, and would shifting the previous output by a
fraction of a pixel stay below the tiles' gate?

  python3 -I tools/bench/qualite/tuiles_panoramique.py --video excerpt.mkv --debut 1026 --images 48 \\
      [--modele ~/modeles/span.onnx] [--fournisseur cuda]

camera     without the scene map or NVOF: the translation of each pair of neighbouring frames by phase
           correlation (refined to a tenth of a pixel), its signed median, and the consistency of its direction,
           |Σ d| / Σ |d|: close to 1 under a pan, close to 0 if the map sees a phantom camera. Then the direct
           translation from the first frame to the last, which must equal the sum of the pairs.
souspixel  with --modele (one of the player's 2× SPANs, or any three-plane 2× network): the first frame, a window
           in the middle, shifted by δ in Lanczos (a pan's compositor); its full computation against the output
           of the previous frame shifted by 2δ (bicubic, Lanczos) or reused as is. Differences like the tiles'
           gate: worst 16 × 16 block (mean difference of the three planes, 8-bit levels), 99th percentile of the
           blocks, mean difference; gate: worst block below 1, mean difference below 0.05. An integer input
           shift serves as a witness: 2 pixels is exact for SPAN (no unshuffle), 1 is not.

Needs numpy, ffmpeg, and onnxruntime for souspixel. Measured with ArtCNN C4F32 on three frames of a bench episode
(4:53, 720p): a sub-pixel shift of the output differs by 1.3 to 2.9 levels in the worst block whatever the filter
(0.1 to 0.3 of mean difference), and reuse without a shift by 1.4 to 1.6 from δ = 0.05.
"""
import argparse
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DELTAS = (0.02, 0.05, 0.1, 0.25, 0.4125, 0.5, 1.0, 2.0)
BLOCK = 16


def decode(video, start, count, size):
    """count RGB frames (H × W × 3, float64 in levels 0 to 255) from start seconds, at the given size."""
    w, h = size
    cmd = ["ffmpeg", "-v", "error", "-ss", str(start), "-i", video, "-vf",
           f"scale={w}:{h}:flags=bicubic:in_color_matrix=bt709:in_range=tv:out_range=pc", "-frames:v",
           str(count), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    n = len(raw) // (w * h * 3)
    return np.frombuffer(raw[: n * w * h * 3], np.uint8).reshape(n, h, w, 3).astype(np.float64)


def luma(rgb):
    return rgb @ np.array([0.2126, 0.7152, 0.0722])


def phase_shift(a, b):
    """The translation (dx, dy) that leads a onto b (b(x) ≈ a(x − d)) to the pixel through the phase correlation
    peak, then refined by Lucas-Kanade (refine), and the peak's height (1: a pure shift)."""
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    fa, fb = np.fft.fft2((a - a.mean()) * win), np.fft.fft2((b - b.mean()) * win)
    cross = np.conj(fa) * fb
    r = np.real(np.fft.ifft2(cross / (np.abs(cross) + 1e-12)))
    h, w = r.shape
    y, x = np.unravel_index(np.argmax(r), r.shape)

    def vertex(m, c, p):
        den = m - 2.0 * c + p
        return 0.0 if den == 0.0 else 0.5 * (m - p) / den

    fy = vertex(r[(y - 1) % h, x], r[y, x], r[(y + 1) % h, x])
    fx = vertex(r[y, (x - 1) % w], r[y, x], r[y, (x + 1) % w])
    y = y - h if y > h // 2 else y
    x = x - w if x > w // 2 else x
    dx, dy = refine(a, b, x + fx, y + fy)
    return dx, dy, float(r.max())


def refine(a, b, dx, dy, steps=4, margin=24):
    """Lucas-Kanade on a translation: b brought back by (dx, dy) must land on a; the peak alone is biased by about
    a tenth of a pixel (trial: 0.89 read for 0.8)."""
    for _ in range(steps):
        back = shift(b[:, :, None], -dx, -dy, "bicubique")[:, :, 0]
        mean = 0.5 * (a + back)
        gy, gx = np.gradient(mean)
        sl = (slice(margin, -margin), slice(margin, -margin))
        gx, gy, e = gx[sl], gy[sl], (back - a)[sl]
        m = np.array([[np.sum(gx * gx), np.sum(gx * gy)], [np.sum(gx * gy), np.sum(gy * gy)]])
        if abs(np.linalg.det(m)) < 1e-9:
            break
        ex, ey = np.linalg.solve(m, [np.sum(gx * e), np.sum(gy * e)])
        dx, dy = dx - ex, dy - ey
        if abs(ex) + abs(ey) < 1e-3:
            break
    return dx, dy


def camera(frames):
    """The translations of the neighbouring pairs and the summary: signed median, consistency, direct against
    sum."""
    lum = [luma(f) for f in frames]
    pairs = [phase_shift(lum[i], lum[i + 1]) for i in range(len(lum) - 1)]
    d = np.array([(dx, dy) for dx, dy, _ in pairs])
    norms = np.hypot(d[:, 0], d[:, 1])
    travelled = norms.sum()
    total = d.sum(axis=0)
    direct = phase_shift(lum[0], lum[-1])
    return {"paires": pairs, "mediane": tuple(np.median(d, axis=0)), "norme_mediane": float(np.median(norms)),
            "coherence": float(np.hypot(*total) / travelled) if travelled > 0 else 0.0,
            "somme": tuple(total), "directe": direct[:2]}


def kernel(name, t):
    t = np.abs(t)
    if name == "bicubique":  # Keys a = −0,5 (Catmull-Rom)
        a = -0.5
        return np.where(t <= 1, (a + 2) * t**3 - (a + 3) * t**2 + 1,
                        np.where(t < 2, a * t**3 - 5 * a * t**2 + 8 * a * t - 4 * a, 0.0))
    if name == "lanczos3":
        return np.where(t < 3, np.sinc(t) * np.sinc(t / 3), 0.0)
    raise ValueError(name)


def shift_axis(img, d, axis, name):
    """img shifted by d pixels along axis (output(x) = img(x − d)), edges repeated."""
    n = int(np.floor(d))
    f = d - n
    taps = np.arange(-3, 5)
    weights = kernel(name, taps - f) if f else (taps == 0).astype(np.float64)
    weights = weights / weights.sum()
    idx = np.arange(img.shape[axis])
    out = np.zeros_like(img)
    for t, w in zip(taps, weights):
        if w:
            out += w * np.take(img, np.clip(idx - n - t, 0, img.shape[axis] - 1), axis=axis)
    return out


def shift(img, dx, dy, name):
    """img (H × W × C) shifted by (dx, dy)."""
    return shift_axis(shift_axis(img, dx, 1, name), dy, 0, name)


def shift_x(img, d, name):
    return shift_axis(img, d, 1, name)


def gate(ref, test, margin):
    """Worst block, 99th percentile of the blocks and mean difference, in levels, outside a margin (the repeated
    edges)."""
    err = np.abs(ref - test).mean(axis=2)[margin:-margin, margin:-margin]
    h, w = err.shape[0] // BLOCK * BLOCK, err.shape[1] // BLOCK * BLOCK
    blocks = err[:h, :w].reshape(h // BLOCK, BLOCK, w // BLOCK, BLOCK).mean(axis=(1, 3))
    return float(blocks.max()), float(np.percentile(blocks, 99)), float(err.mean())


def subpixel(net, frame, window, deltas):
    """The differences at the gate of each reuse, for each δ (input pixels)."""
    h, w, _ = frame.shape
    top, left = (h - window) // 2 & ~1, (w - window) // 2 & ~1
    a = frame[top:top + window, left:left + window]

    def upscale(img):
        return 255.0 * net.upscale((img / 255.0).transpose(2, 0, 1).astype(np.float32)).transpose(1, 2, 0)

    out_a = upscale(a)
    margin = 64
    rows = []
    for delta in deltas:
        full = upscale(shift_x(a, delta, "lanczos3"))
        for name in ("bicubique", "lanczos3"):
            moved = shift_x(out_a, 2 * delta, name)
            rows.append((delta, f"sortie décalée de 2δ ({name})", *gate(full, moved, margin)))
        rows.append((delta, "sortie reprise sans décalage", *gate(full, out_a, margin)))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--video", required=True)
    p.add_argument("--debut", type=float, default=0.0, help="secondes")
    p.add_argument("--images", type=int, default=48)
    p.add_argument("--taille", default="1920x1080", help="taille de travail du lecteur")
    p.add_argument("--modele", help="un réseau 2× (SPAN) : ajoute la mesure du décalage sous-pixel")
    p.add_argument("--fenetre", type=int, default=512, help="côté de la fenêtre de la mesure sous-pixel")
    p.add_argument("--fournisseur", default="cpu", choices=("cpu", "cuda"))
    p.add_argument("--detail", action="store_true", help="la translation de chaque paire")
    args = p.parse_args()
    size = tuple(int(v) for v in args.taille.split("x"))
    frames = decode(args.video, args.debut, args.images, size)
    if len(frames) < 2:
        raise SystemExit("moins de deux images décodées")
    cam = camera(frames)
    print(f"## Caméra par corrélation de phase ({len(frames)} images dès {args.debut} s, {size[0]} × {size[1]})")
    if args.detail:
        for i, (dx, dy, peak) in enumerate(cam["paires"]):
            print(f"- paire {i} : {dx:+.3f} {dy:+.3f} px (pic {peak:.2f})")
    print(f"- médiane signée : {cam['mediane'][0]:+.3f} {cam['mediane'][1]:+.3f} px par paire ; "
          f"norme médiane {cam['norme_mediane']:.3f} px")
    print(f"- cohérence de direction : {100 * cam['coherence']:.0f} % (près de 100 : un panoramique ; "
          "près de 0 : rien de réel)")
    print(f"- somme des paires {cam['somme'][0]:+.2f} {cam['somme'][1]:+.2f} px, "
          f"translation directe {cam['directe'][0]:+.2f} {cam['directe'][1]:+.2f} px")
    if not args.modele:
        return
    import modeles

    net = modeles.Network(args.modele, provider=args.fournisseur)
    print(f"\n## Sortie décalée contre calcul complet ({net.name}, fenêtre {args.fenetre} px)")
    print("| δ entrée (px) | reprise | pire bloc | 99e centile | écart moyen |")
    print("|---|---|---|---|---|")
    for delta, what, worst, p99, mean in subpixel(net, frames[0], args.fenetre, DELTAS):
        print(f"| {delta:g} | {what} | {worst:.2f} | {p99:.2f} | {mean:.3f} |")
    print("\nPorte des tuiles : pire bloc sous 1 niveau, écart moyen sous 0,05.")


if __name__ == "__main__":
    main()
