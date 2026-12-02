#!/usr/bin/env python3
"""Réserve (docs/interpolation.md) : quelle profondeur pour quel cran ? Simulation sur des épisodes réels, sans GPU.

  reserve_sim.py VIDEO [VIDEO...] [--held 0.7] [--held-cost 0.0] [--start 0.5]

Chaque image source est classée « dessin tenu » (écart moyen de luminance sous --held niveaux 8 bits à la
précédente, comme la reprise de SPAN) ou « nouvelle ». Une nouvelle coûte r fois le budget d'une image (1/cadence,
la part du GPU laissée à TemporalFix et SPAN) ; une tenue en coûte --held-cost fois autant (0 : SPAN repris).
Le GPU calcule les images dans l'ordre, au plus R images devant l'affichage (la réserve ; 4 aujourd'hui, les
images en vol de l'étage), et l'affichage commence --start secondes après le début. Une image qui ne serait pas
prête à son instant d'affichage est sautée sans calcul, comme dans le lecteur.

Sortie : par épisode, la part d'images nouvelles (son inverse borne le cran qu'une réserve infinie tiendrait),
puis la part d'images sautées pour chaque r et chaque profondeur R.
"""
import argparse
import subprocess
import sys

import numpy as np

W, H = 192, 108
RATIOS = (1.0, 1.25, 1.5, 2.0, 2.5, 3.0)
DEPTHS = (("4 img", 4), ("2 s", 2.0), ("5 s", 5.0), ("15 s", 15.0), ("60 s", 60.0))


def source(video):
    """Cadence et luminance réduite de chaque image (ffmpeg, plans gris W × H)."""
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=avg_frame_rate", "-of", "csv=p=0", video],
                           capture_output=True, text=True, check=True).stdout.strip()
    num, den = probe.split("/")
    fps = float(num) / float(den)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "8", "-i", video, "-map", "0:v:0", "-vf",
                          f"scale={W}:{H}:flags=area,format=gray", "-f", "rawvideo", "-"],
                         capture_output=True, check=True).stdout
    return fps, np.frombuffer(raw, np.uint8).reshape(-1, H, W).astype(np.float32)


def news(frames, level):
    diff = np.abs(np.diff(frames, axis=0)).mean(axis=(1, 2))
    return np.concatenate([[True], diff > level])


def missed(cost, ahead, start):
    """Part des images sautées ; temps en budgets d'image, l'image i affichée à start + i. Comme le lecteur, une
    image qui ne serait pas prête à temps est sautée sans calcul (RingStage::passed)."""
    done = 0.0
    late = 0
    for i, c in enumerate(cost):
        at = max(done, i - ahead)  # au plus `ahead` images devant l'affichage
        if at + c > start + i + 1:
            late += 1
            continue
        done = at + c
    return late / len(cost)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("videos", nargs="+")
    parser.add_argument("--held", type=float, default=0.7)
    parser.add_argument("--held-cost", type=float, default=0.0)
    parser.add_argument("--start", type=float, default=0.5)
    parser.add_argument("--held-costs", type=float, nargs="+", help="plusieurs --held-cost d'un même décodage")
    args = parser.parse_args()
    for video in args.videos:
        fps, frames = source(video)
        new = news(frames, args.held)
        for held_cost in args.held_costs or [args.held_cost]:
            report(video, fps, new, held_cost, args.start)


def report(video, fps, new, held_cost, start):
    share = float(new.mean())
    bound = 1 / (share + (1 - share) * held_cost)
    print(f"{video.rsplit('/', 1)[-1][:60]} : {len(new)} images, {fps:.3f} i/s, "
          f"{100 * share:.1f} % nouvelles, tenue à {held_cost:g} (cran tenable au mieux ×{bound:.2f})")
    print("  r      " + "".join(f"{name:>9}" for name, _ in DEPTHS))
    for r in RATIOS:
        cost = np.where(new, r, r * held_cost)
        cells = []
        for _, depth in DEPTHS:
            ahead = depth if isinstance(depth, int) else depth * fps
            cells.append(f"{100 * missed(cost, ahead, start * fps):8.1f}%")
        print(f"  ×{r:<5.2f}" + "".join(cells))
    sys.stdout.flush()


if __name__ == "__main__":
    main()
