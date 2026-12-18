#!/usr/bin/env python3
"""Flicker measurement: two (or more) player outputs on the same frames, which one shakes the least.

  python3 -I tools/bench/qualite/scintillement.py SANS_TF.mkv AVEC_TF.mkv --source EXCERPT.mkv \\
      --flux nvof --nvof-dump PATH/nvof_dump [--porte 0.9] [--md r.md] [--json r.json]
  python3 -I tools/bench/qualite/scintillement.py A.mkv B.mkv --source EXCERPT.mkv --flux rife --rife rife_v4.25.onnx

The outputs are player exports (export-lossless, without interpolation) of the same excerpt, and the source is
that excerpt (--source-debut if it starts earlier than the exports). The tool refuses outputs at another frame
rate than the source or shifted by frames, and reports different lengths. For each pair of frames N, N+1:

  - the flow comes from the source, never from an output (it would be judge and party), and serves all outputs.
    NVOF (external nvof_dump oracle; the backward flow N+1 → N and the forward one for consistency) or, without
    an NVIDIA card, RIFE on the processor. Both frames are moved towards the middle of the pair, each by half of
    the way: the resampling blur is then the same on both sides and does not count as a difference;
  - an overall sub-pixel translation then corrects the flow on the source (global Lucas-Kanade): RIFE does not
    see a motion of less than one pixel per frame, NVOF stops at a quarter of a pixel, and a badly aligned slow
    pan would count as flicker;
  - the flow is "safe" where it aligns the source itself (blurred difference below --seuil levels), where it
    does not read outside the image and, with NVOF, where forward and backward cancel out. The same mask holds
    for all outputs;
  - the pair is a cut if less than 30 % of the image is safe, a fade or a flash if the source's aligned mean
    luminance changes by more than --fondu levels: both are excluded, a cut opens a new shot;
  - an output's score is the mean luminance difference (8-bit levels, read in 16 bits: a 10-bit export keeps
    its quarter levels) between its two aligned frames, over the safe mask. The source's grain and compression
    enter it equally for all outputs: only the difference between outputs counts, never a lone score against
    the source.

The report is per shot (never a mean of the video, where a failed shot drowns): each output's score and the best
one. --porte F: exit with an error if the last output is not ahead of the first on at least F of the shots (SPAN
without TemporalFix, then with it, --porte 0.9).

Without --source, the flow comes from the first output: to be avoided, it favours that output.
Needs python3 with numpy, ffmpeg and ffprobe; onnx and onnxruntime for --flux rife. The alignment is in
recalage.py; the pairs of a batch are measured in parallel (WORKERS threads), the videos are decoded ahead.
"""
import argparse
import concurrent.futures
import functools
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from recalage import Aligned, Sampler, box, grid, luma, scale  # noqa: E402,F401  (box, scale: test_banc.py)

CUT_SAFE = 0.30  # minimum safe share of a pair from the same shot
GRID = 4  # NVOF: one vector per 4 × 4 block (nvof_dump)
# Pairs measured in parallel, on threads: numpy releases the GIL on large arrays. At most 8 (memory: about a
# hundred MB per pair in 1080p).
WORKERS = max(1, min(8, os.cpu_count() or 1))


# The flow providers: refs (list of H × W × 3 uint8 frames of the source) → per pair, a function without
# arguments that returns its Aligned. The bulk of the work (full-size flows) is thus done in the thread that
# measures the pair, and a pair's memory leaves with it.

def _nvof_aligned(v, w, h):
    """The Aligned of a pair from nvof_dump's file (int16 S10.5, forward then backward)."""
    cw, ch = (w + GRID - 1) // GRID, (h + GRID - 1) // GRID
    v = v.astype(np.float32) / 32.0
    # nvof_dump: the forward flow on N's grid, pointing into N+1, then the backward one on N+1's.
    fwd = scale(v[:ch * cw * 2].reshape(ch, cw, 2).transpose(2, 0, 1), w, h, GRID)
    bwd = scale(v[ch * cw * 2:].reshape(ch, cw, 2).transpose(2, 0, 1), w, h, GRID)
    gx, gy = grid(h, w)
    # Forward and backward: the backward vector, followed by the forward vector where it leads, comes back to
    # the point.
    at = Sampler(gx + bwd[0], gy + bwd[1], h, w)
    err = np.hypot(bwd[0] + at(fwd[0]), bwd[1] + at(fwd[1]))
    # Each frame goes half of the way to the middle of the pair (the same blur on both sides).
    return Aligned(0.5 * bwd, -0.5 * bwd, err <= 1.0 + 0.05 * np.hypot(bwd[0], bwd[1]))


def flux_nvof(tool):
    def run(refs):
        h, w = refs[0].shape[:2]
        cw, ch = (w + GRID - 1) // GRID, (h + GRID - 1) // GRID
        with tempfile.TemporaryDirectory() as tmp:
            raws = []
            for i, ref in enumerate(refs):
                path = os.path.join(tmp, f"{i}.raw")
                np.clip(np.rint(16.0 + 219.0 / 255.0 * luma(ref)), 0, 255).astype(np.uint8).tofile(path)
                raws.append(path)
            outs = [os.path.join(tmp, f"{i}.flow") for i in range(len(refs) - 1)]
            tasks = "".join(f"{w}\t{h}\t{raws[i]}\t{raws[i + 1]}\t{o}\n" for i, o in enumerate(outs))
            done = subprocess.run([tool], input=tasks, text=True, capture_output=True, check=False)
            if done.returncode != 0:
                raise SystemExit(f"nvof_dump : {done.stderr.strip()}")
            result = []
            for o in outs:
                if not os.path.exists(o) or os.path.getsize(o) != ch * cw * 8:
                    raise SystemExit(f"nvof_dump : flux absent ou tronqué pour la paire {len(result)} du lot")
                result.append(functools.partial(_nvof_aligned, np.fromfile(o, np.int16), w, h))
            return result

    return run


def flux_rife(model, height):
    import modeles
    import rife_taille

    sess, names = rife_taille.motion_session(model)
    if sess.get_inputs()[0].shape[1] != 11:
        raise SystemExit(f"{model} : un RIFE à 11 plans (v1) est attendu, comme rife_taille.py")

    def run(refs):
        h, w = refs[0].shape[:2]
        fh = min(h, height)
        fw = int(round(w * fh / h / 2)) * 2
        # Area-average reduction, like the player's Area filter in front of RIFE.
        imgs = [r.transpose(2, 0, 1).astype(np.float32) / 255.0 for r in refs]
        if (fw, fh) != (w, h):
            imgs = [rife_taille.resize(i, fw, fh, rife_taille._area_axis) for i in imgs]
        def aligned(flow):
            flow = scale(flow, w, h)
            flow[0::2] *= w / fw
            flow[1::2] *= h / fh
            return Aligned(flow[0:2], flow[2:4])

        # ONNX Runtime has its own threads: the pairs go through RIFE one after the other.
        return [functools.partial(aligned, rife_taille.estimate(sess, names, a, b, 2 * modeles.ALIGN)[1])
                for a, b in zip(imgs, imgs[1:])]

    return run


@functools.lru_cache(maxsize=None)
def _pool():
    return concurrent.futures.ThreadPoolExecutor(WORKERS)


def measure_pairs(refs, outs, flux, seuil, fondu):
    """The pairs of a batch, measured in parallel: ("coupe" | "fondu" | "ok", {output: (mean, 95th
    percentile)}). flux returns per pair an Aligned, or a function that returns it."""
    pairs = flux(refs)
    ys = list(_pool().map(luma, refs))

    def one(k):
        al = pairs[k]() if callable(pairs[k]) else pairs[k]
        al.refine(ys[k], ys[k + 1])
        ra, rb = al.pair(ys[k], ys[k + 1])
        safe = al.inside & (box(np.abs(ra - rb)) < seuil)
        if safe.mean() < CUT_SAFE:
            return ("coupe", {})
        if abs(float(ra[safe].mean()) - float(rb[safe].mean())) > fondu:
            return ("fondu", {})
        scores = {}
        for name, frames in outs.items():
            oa, ob = al.pair(frames[k], frames[k + 1])
            d = np.abs(oa - ob)[safe]
            scores[name] = (float(d.mean()), float(np.percentile(d, 95)))
        return ("ok", scores)

    return list(_pool().map(one, range(len(pairs))))


def shots(rows, names, min_pairs):
    """The pairs grouped into shots (a cut closes the shot), each with the mean score of each output."""
    out, cur = [], None

    def close():
        if cur and len(cur["ok"]) >= min_pairs:
            sc = {n: float(np.mean([s[n][0] for s in cur["ok"]])) for n in names}
            p95 = {n: float(np.mean([s[n][1] for s in cur["ok"]])) for n in names}
            out.append({"plan": len(out) + 1, "debut": cur["debut"], "fin": cur["fin"], "paires": len(cur["ok"]),
                        "exclues": cur["exclues"], "scores": sc, "p95": p95, "meilleure": min(sc, key=sc.get)})

    for k, (kind, scores) in enumerate(rows):
        if kind == "coupe":
            close()
            cur = None
            continue
        if cur is None:
            cur = {"debut": k, "fin": k + 1, "ok": [], "exclues": 0}
        cur["fin"] = k + 1
        if kind == "ok":
            cur["ok"].append(scores)
        else:
            cur["exclues"] += 1
    close()
    return out


def offset(refs, frames, reach=2):
    """An output's offset on the source, in frames, within ±reach: the one where the frames look most alike
    (luminance correlation, insensitive to the grade, SDR or PQ). 0 if nothing decides (held drawing)."""
    def corr(a, b):
        a, b = a - a.mean(), b - b.mean()
        return float((a * b).mean() / max(1e-6, np.sqrt((a * a).mean() * (b * b).mean())))

    n = min(len(refs), len(frames))
    ys = [luma(r[::4, ::4]) for r in refs[:n]]  # one pixel in sixteen is enough to recognise the frame
    fs = [f[::4, ::4] for f in frames[:n]]
    score = {o: np.mean([corr(ys[i], fs[i + o]) for i in range(max(0, -o), min(n, n - o))])
             for o in range(-reach, reach + 1) if n - abs(o) >= 4}
    if not score:
        return 0
    best = max(score, key=score.get)
    return best if score[best] > score[0] + 0.02 else 0


def run(refs, outs, flux, seuil=10.0, fondu=0.75, chunk=32, min_pairs=8):
    """refs: iterable of source frames (H × W × 3 uint8); outs: {name: iterable of H × W luminances}. Reads in
    batches of chunk frames (the next batch takes up the last one), returns (shots, pair count). An output
    shifted on the source stops everything (its pairs would be aligned by another pair's flow); different
    lengths show in the count ("inegales")."""
    names = list(outs)
    iters = [iter(refs)] + [iter(outs[n]) for n in names]
    buf = [[] for _ in iters]
    rows = []
    first = True
    while True:
        for b, it in zip(buf, iters):
            while len(b) < chunk:
                frame = next(it, None)
                if frame is None:
                    break
                b.append(frame)
        n = min(len(b) for b in buf)
        if n < 2:
            break
        if first:
            for i, nm in enumerate(names):
                shift = offset(buf[0][:n], buf[i + 1][:n])
                if shift:
                    # frames[i + shift] looks like source frame i: output frame max(0, shift) is source frame
                    # max(0, -shift).
                    raise SystemExit(f"l'image {max(0, shift)} de « {nm} » est l'image {max(0, -shift)} de la source : "
                                     "même extrait, même début (--source-debut), sans interpolation")
            first = False
        rows += measure_pairs(buf[0][:n], {nm: buf[i + 1][:n] for i, nm in enumerate(names)}, flux, seuil, fondu)
        if n < chunk:
            break
        buf = [b[n - 1:] for b in buf]
    count = {kind: sum(1 for r in rows if r[0] == kind) for kind in ("ok", "coupe", "fondu")}
    # One stream longer than another: frames remain in its batch or behind.
    count["inegales"] = any(len(b) > n for b in buf) or any(next(it, None) is not None for it in iters)
    return shots(rows, names, min_pairs), count


def verdict(plans, first, last):
    """Share of the shots where last flickers less than first."""
    if not plans:
        return 0.0
    return sum(1 for p in plans if p["scores"][last] < p["scores"][first]) / len(plans)


def markdown(plans, names, count, part):
    lines = [f"Paires : {count['ok']} mesurées, {count['coupe']} coupes, {count['fondu']} fondus ou éclairs. "
             f"Plans retenus : {len(plans)}." + (" Les vidéos n'ont pas la même longueur : seul le début commun est "
                                                  "mesuré." if count.get("inegales") else ""), "",
             f"« {names[-1]} » devant « {names[0]} » sur {part:.0%} des plans.", "",
             "| Plan | Images | Paires | " + " | ".join(names) + " | Meilleure |",
             "|---|---|---|" + "---|" * len(names) + "---|"]
    for p in plans:
        cells = " | ".join(f"{p['scores'][n]:.3f}" for n in names)
        lines.append(f"| {p['plan']} | {p['debut']}–{p['fin']} | {p['paires']} | {cells} | {p['meilleure']} |")
    return "\n".join(lines) + "\n"


def decode(video, size, rgb, start=None, limit=None):
    """The video's frames, one by one, at the given size (area mean): RGB uint8, or luminance read in 16 bits (a
    10-bit export keeps its quarter levels)."""
    w, h = size
    cmd = ["ffmpeg", "-v", "error", "-i", video]
    if start:
        cmd += ["-ss", str(start)]
    cmd += ["-vf", f"scale={w}:{h}:flags=area"] + (["-frames:v", str(limit)] if limit else [])
    cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24" if rgb else "rgb48le", "-"]
    dtype = np.dtype(np.uint8) if rgb else np.dtype("<u2")
    size = w * h * 3 * dtype.itemsize
    # ffmpeg's errors kept apart: read when it ends by itself, silenced when it is stopped before the end
    # ("Broken pipe").
    with tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err)
        try:
            while True:
                raw = proc.stdout.read(size)
                if len(raw) < size:
                    break
                frame = np.frombuffer(raw, dtype).reshape(h, w, 3)
                yield frame if rgb else luma(frame)
            if proc.wait() != 0:
                err.seek(0)
                raise SystemExit(f"ffmpeg, {os.path.basename(video)} : {err.read().decode(errors='replace').strip()}")
        finally:
            proc.kill()
            proc.wait()


def prefetch(frames, depth):
    """The frames of an iterable, decoded ahead in a separate thread (at most depth waiting): ffmpeg and the
    luminance conversion work while the pairs are measured."""
    q, end = queue.Queue(depth), object()

    def work():
        try:
            for frame in frames:
                q.put(frame)
            q.put(end)
        except BaseException as e:  # noqa: B036 — the error (ffmpeg, SystemExit) goes back to the main thread
            q.put(e)

    threading.Thread(target=work, daemon=True).start()
    while (item := q.get()) is not end:
        if isinstance(item, BaseException):
            raise item
        yield item


def rate(video):
    """The video's frame rate in frames per second (ffprobe: r_frame_rate, otherwise avg_frame_rate), or an exit
    with an error if it is unreadable. The value alone, without a key: depending on the version, ffprobe's csv
    output ends with a comma ("24000/1001,")."""
    err = ""
    for key in ("r_frame_rate", "avg_frame_rate"):
        done = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", f"stream={key}",
                               "-of", "default=noprint_wrappers=1:nokey=1", video],
                              capture_output=True, text=True, check=False)
        err = done.stderr.strip() or err
        num, _, den = (done.stdout.strip().splitlines() or [""])[0].strip().rstrip(",").partition("/")
        try:
            value = float(num) / float(den or 1)
        except (ValueError, ZeroDivisionError):
            continue  # "0/0": ffprobe does not know
        if value > 0:
            return value
    raise SystemExit(f"ffprobe, {os.path.basename(video)} : {err or 'pas de cadence lisible'}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sorties", nargs="+", help="les exports du lecteur, deux ou plus, sur le même passage")
    p.add_argument("--source", help="le passage source (le flux en vient ; sinon de la première sortie)")
    p.add_argument("--source-debut", type=float, help="secondes à sauter dans la source pour s'aligner")
    p.add_argument("--flux", choices=("nvof", "rife"), required=True)
    p.add_argument("--nvof-dump", help="l'exécutable externe nvof_dump (branche dev/nvof)")
    p.add_argument("--rife", help="un RIFE livré (11 plans), pour --flux rife")
    p.add_argument("--hauteur-rife", type=int, default=720, help="hauteur où RIFE estime le flux (720)")
    p.add_argument("--taille", default="1920x1080", help="taille de la mesure (1920x1080)")
    p.add_argument("--images", type=int, help="au plus ce nombre d'images")
    p.add_argument("--seuil", type=float, default=10.0, help="écart de la source recalée au-delà duquel le flux "
                   "n'est pas sûr, en niveaux (10)")
    p.add_argument("--fondu", type=float, default=0.75, help="variation de luminance moyenne d'un fondu (0,75)")
    p.add_argument("--plan-min", type=int, default=8, help="paires mesurées minimales d'un plan retenu (8)")
    p.add_argument("--porte", type=float, help="part des plans où la dernière sortie doit être devant la première")
    p.add_argument("--md")
    p.add_argument("--json")
    a = p.parse_args()
    if len(a.sorties) < 2:
        p.error("deux sorties au moins")
    if a.flux == "nvof" and not a.nvof_dump:
        p.error("--flux nvof demande --nvof-dump")
    if a.flux == "rife" and not a.rife:
        p.error("--flux rife demande --rife")
    try:
        size = tuple(int(v) for v in a.taille.split("x"))
    except ValueError:
        size = ()
    if len(size) != 2 or min(size) < 64 or size[0] % 2 or size[1] % 2:
        p.error("--taille : LARGEURxHAUTEUR, paires, 64 au moins (NVOF ne prend pas de taille impaire)")
    if a.source:
        source_rate = rate(a.source)
        for s in a.sorties:
            if abs(rate(s) - source_rate) > 0.01:
                p.error(f"{s} : {rate(s):.3f} i/s contre {source_rate:.3f} pour la source (interpolation ?)")
    names = []
    for s in a.sorties:
        base = os.path.splitext(os.path.basename(s))[0]
        names.append(base if base not in names else f"{base}-{len(names) + 1}")
    if a.source is None:
        print("sans --source : le flux vient de la première sortie, qu'il favorise", file=sys.stderr)
    flux = flux_nvof(a.nvof_dump) if a.flux == "nvof" else flux_rife(a.rife, a.hauteur_rife)
    depth = 40  # a batch and a bit more
    refs = prefetch(decode(a.source or a.sorties[0], size, True, a.source_debut if a.source else None, a.images),
                    depth)
    outs = {n: prefetch(decode(s, size, False, None, a.images), depth) for n, s in zip(names, a.sorties)}
    plans, count = run(refs, outs, flux, a.seuil, a.fondu, min_pairs=a.plan_min)
    if count["ok"] == 0:
        raise SystemExit("aucune paire mesurée : vidéos illisibles, trop courtes, ou que des coupes")
    part = verdict(plans, names[0], names[-1])
    text = markdown(plans, names, count, part)
    print(text)
    if a.md:
        with open(a.md, "w", encoding="utf-8") as f:
            f.write("# Scintillement\n\n" + text)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump({"sorties": names, "flux": a.flux, "taille": a.taille, "paires": count, "plans": plans,
                       "devant": part, "porte": a.porte}, f, indent=1, ensure_ascii=False)
    if a.porte is not None and (not plans or part < a.porte):
        print(f"porte non passée : {part:.0%} des plans, {a.porte:.0%} demandés", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
