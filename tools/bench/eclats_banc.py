#!/usr/bin/env python3
"""Banc des éclats : la carte des émetteurs du grade HDR anime, avec et sans chaque essai de détection
(--effect-halo, --effect-spark-context, --effect-cap ; docs/hdr-anime.md, « Essais de détection »).

    python3 -I tools/bench/eclats_banc.py ETIQUETTES.toml --kirari=build/linux-prefix/src/app/kirari --out=DOSSIER
        [--essais=halo,spark,cap,tous] [--window=WxH] [--garder]

Pour chaque image du fichier d'étiquettes (format : tools/bench/eclats.exemple.toml), le lecteur tourne sous
Xvfb (xvfb-run -a), en Vulkan logiciel, sans SPAN ni interpolation, avec --effect-mask-raw : la carte nue,
lumière, lueur et étincelle de 0 à 1 dans R, V et B (sortie SDR). E = max(lumière, étincelle). Sorties :
- par image et par variante, la part des pixels E > 0,5 dans les rectangles « surface » (faux positifs) et
  « lumière » (vrais positifs) ;
- pour chaque [[suite]] (une vidéo, ou une liste d'images jouées en boucle à 24 i/s), le scintillement sur N
  présentations de suite : variance temporelle moyenne de E, et part des pixels qui franchissent 0,5 d'une
  présentation à la suivante. En Vulkan logiciel, le lecteur saute des images (une image 4K prend près d'une
  seconde) : la suite mesure alors des présentations, pas des images voisines ; sur un GPU, ou avec une petite
  --window, elles se suivent.
Une image « pq » (un instantané .pq.ppm du lecteur, déjà gradé) est ramenée à une source SDR BT.709 : les nits
divisés par le blanc des surfaces (203 × 1,15), gamma 2,4 ; les lumières déjà montées y sont écrêtées au blanc,
comme dans la source d'origine. Une image « sdr » (PNG, PPM 8 ou 16 bits, vidéo) est jouée telle quelle. Les
rectangles sont en pixels de l'image donnée et suivent sa mise à l'échelle dans la fenêtre (--window, défaut :
la taille de l'image). Le résumé est écrit dans DOSSIER/resume.tsv et à l'écran.

--self-test : les mesures et la lecture des étiquettes, sans lecteur.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import hdr  # noqa: E402

SURFACE_WHITE = 203.0 * 1.15  # le blanc des surfaces du grade (kAnimeLift, src/render/grade_params.h)
CLASSES = {"surface": "surface", "lumière": "lumiere", "lumiere": "lumiere"}
TRIALS = {
    "defaut": [],
    "halo": ["--effect-halo"],
    "spark": ["--effect-spark-context"],
    "cap": ["--effect-cap"],
    "tous": ["--effect-halo", "--effect-spark-context", "--effect-cap"],
}

# --- Étiquettes ---


def read_labels(path):
    """Les images et les suites d'un fichier d'étiquettes ; les chemins relatifs partent de son dossier."""
    with open(path, "rb") as f:
        doc = tomllib.load(f)
    base = Path(path).resolve().parent
    images = []
    for entry in doc.get("image", []):
        kind = entry.get("source", "pq")
        if kind not in ("pq", "sdr"):
            raise ValueError(f"{entry.get('fichier')} : source « {kind} » inconnue (pq ou sdr)")
        rects = []
        for rect in entry.get("rect", []):
            cls = CLASSES.get(rect.get("classe", ""))
            if cls is None:
                raise ValueError(f"{entry.get('fichier')} : classe « {rect.get('classe')} » (surface ou lumière)")
            x, y, w, h = (int(rect[k]) for k in ("x", "y", "l", "h"))
            if w <= 0 or h <= 0:
                raise ValueError(f"{entry.get('fichier')} : rectangle vide ({x}, {y}, {w}, {h})")
            rects.append({"classe": cls, "nom": rect.get("nom", ""), "rect": (x, y, w, h)})
        images.append({"fichier": base / entry["fichier"], "source": kind, "rects": rects})
    suites = []
    for entry in doc.get("suite", []):
        files = [base / f for f in entry.get("fichiers", [])]
        clip = base / entry["fichier"] if "fichier" in entry else None
        if (clip is None) == (not files):
            raise ValueError("une [[suite]] a soit « fichier » (une vidéo), soit « fichiers » (des images)")
        suites.append({"nom": entry.get("nom", (clip or files[0]).stem), "fichier": clip, "fichiers": files,
                       "source": entry.get("source", "pq"), "debut": float(entry.get("debut", 0.0)),
                       "images": int(entry.get("images", 24))})
    return images, suites


# --- Mesures ---


def emitter_of(raw):
    """E d'une capture de la carte nue (h × l × 3, 0 à 1) : la lumière (R) ou l'étincelle (B)."""
    return np.maximum(raw[..., 0], raw[..., 2])


def placed(rect, source_size, window_size):
    """Le rectangle de l'image source dans la capture : l'image tient dans la fenêtre, centrée, rapport gardé."""
    sw, sh = source_size
    ww, wh = window_size
    scale = min(ww / sw, wh / sh)
    ox = (ww - sw * scale) / 2.0
    oy = (wh - sh * scale) / 2.0
    x, y, w, h = rect
    x0 = int(round(ox + x * scale))
    y0 = int(round(oy + y * scale))
    x1 = int(round(ox + (x + w) * scale))
    y1 = int(round(oy + (y + h) * scale))
    return max(x0, 0), max(y0, 0), min(max(x1, x0 + 1), ww), min(max(y1, y0 + 1), wh)


def class_parts(emitter, rects, source_size):
    """Par classe, la part des pixels E > 0,5 dans ses rectangles (None sans rectangle de cette classe)."""
    wh, ww = emitter.shape
    lit = {"surface": [0, 0], "lumiere": [0, 0]}
    for item in rects:
        x0, y0, x1, y1 = placed(item["rect"], source_size, (ww, wh))
        patch = emitter[y0:y1, x0:x1]
        lit[item["classe"]][0] += int((patch > 0.5).sum())
        lit[item["classe"]][1] += patch.size
    return {cls: (on / total if total else None) for cls, (on, total) in lit.items()}


def flicker(emitters):
    """Scintillement d'une suite de cartes E : variance temporelle moyenne, et part moyenne des pixels qui
    franchissent 0,5 entre deux présentations voisines."""
    stack = np.stack(emitters)
    variance = float(stack.var(axis=0).mean())
    if len(emitters) < 2:
        return variance, 0.0
    on = stack > 0.5
    toggles = float((on[1:] != on[:-1]).mean())
    return variance, toggles


# --- Sources et lecteur ---


def pq_to_sdr(pq):
    """Un instantané PQ BT.2020 du lecteur vers des codes SDR BT.709 (gamma 2,4), le blanc des surfaces à 1."""
    nits = hdr.pq_to_nits(pq)
    to709 = np.linalg.inv(hdr.BT709_TO_2020)
    linear = np.clip(nits @ to709.T / SURFACE_WHITE, 0.0, 1.0)
    return np.power(linear, 1.0 / 2.4)


def write_ppm16(path, codes):
    h, w, _ = codes.shape
    with open(path, "wb") as f:
        f.write(f"P6\n{w} {h}\n65535\n".encode())
        f.write(np.round(np.clip(codes, 0.0, 1.0) * 65535.0).astype(">u2").tobytes())


def source_frame(path, kind, work, index):
    """Le chemin d'une image jouable et sa taille : un .pq.ppm passe en SDR, une image SDR reste telle quelle."""
    if kind == "pq":
        pq = hdr.read_ppm16(path, strict16=False)
        out = work / f"source-{index:04d}.ppm"
        write_ppm16(out, pq_to_sdr(pq))
        return out, (pq.shape[1], pq.shape[0])
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=width,height", "-of", "csv=p=0", str(path)],
                           capture_output=True, text=True, check=True)
    w, h = (int(v) for v in probe.stdout.strip().split(",")[:2])
    return Path(path), (w, h)


def encode(frames, clip, seconds=None):
    """Les images en une vidéo FFV1 10 bits BT.709 à 24 i/s : une image seule tient `seconds`."""
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y"]
    if len(frames) == 1:
        cmd += ["-loop", "1", "-t", f"{seconds or 4}", "-framerate", "24", "-i", str(frames[0])]
    else:
        listing = clip.with_suffix(".txt")
        listing.write_text("".join(f"file '{f}'\nduration {1 / 24:.6f}\n" for f in frames))
        cmd += ["-f", "concat", "-safe", "0", "-i", str(listing)]
    cmd += ["-r", "24", "-c:v", "ffv1", "-pix_fmt", "yuv444p10le", "-color_primaries", "bt709",
            "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv", str(clip)]
    subprocess.run(cmd, check=True)


def run_player(kirari, clip, snapshot, window, extra, count=1, start=0.0, at=2.0):
    """Une lecture sous Xvfb qui capture la carte nue ; rend les captures, dans l'ordre."""
    data = Path(tempfile.mkdtemp(prefix="eclats-reglages-"))
    try:
        cmd = ["xvfb-run", "-a", "-s", f"-screen 0 {window[0]}x{window[1]}x24", str(kirari), "play", str(clip),
               "--debug", "--software-gpu", "--mute", "--no-resume", "--no-upscale", "--work-height=0", "--rife=0",
               f"--window={window[0]}x{window[1]}", f"--data-dir={data}", f"--start={start}",
               f"--snapshot={snapshot}", f"--snapshot-at={at}", f"--snapshot-frames={count}",
               f"--seconds={at + 3 + count / 4}", "--effect-mask-raw", *extra]
        if count == 1:
            shots = [snapshot]
        else:
            stem = str(snapshot)[:-len(".ppm")]
            shots = [Path(f"{stem}-{k:03d}.ppm") for k in range(1, count + 1)]
        log = snapshot.with_suffix(".log")
        # Sous Vulkan logiciel, une lecture lente finit parfois avant la dernière capture : un second essai.
        for _ in range(2):
            done = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
            log.write_text(done.stdout + done.stderr)
            missing = [s for s in shots if not s.exists()]
            if done.returncode == 0 and not missing:
                return shots
        raise RuntimeError(f"lecture en échec (code {done.returncode}, {len(missing)} captures manquantes), voir {log}")
    finally:
        shutil.rmtree(data, ignore_errors=True)


def capture(path):
    return hdr.read_ppm16(path, strict16=False)


# --- Banc ---


def bench_images(args, images, work, rows):
    for index, image in enumerate(images):
        frame, size = source_frame(image["fichier"], image["source"], work, index)
        window = args.window or size
        clip = work / f"image-{index:04d}.mkv"
        encode([frame], clip)
        for variant in args.essais:
            shot = work / f"image-{index:04d}-{variant}.ppm"
            try:
                emitter = emitter_of(capture(run_player(args.kirari, clip, shot, window, TRIALS[variant])[0]))
            except RuntimeError as error:
                print(f"{image['fichier'].name}, {variant} : {error}", file=sys.stderr)
                rows.append(("image", image["fichier"].name, f"{variant} (échec)", None, None, None, None, None))
                continue
            parts = class_parts(emitter, image["rects"], size)
            rows.append(("image", image["fichier"].name, variant, parts["surface"], parts["lumiere"],
                         float((emitter > 0.5).mean()), None, None))


def bench_suites(args, suites, work, rows):
    for index, suite in enumerate(suites):
        if suite["fichier"] is not None:
            clip, size = suite["fichier"], source_frame(suite["fichier"], "sdr", work, 0)[1]
        else:
            frames = []
            for k, f in enumerate(suite["fichiers"]):
                frame, size = source_frame(f, suite["source"], work, 1000 * (index + 1) + k)
                frames.append(frame)
            # La liste reprise en boucle : la lecture dure au moins `images` images et deux secondes de plus.
            loop = frames * -(-(suite["images"] + 72) // len(frames))
            clip = work / f"suite-{index:04d}.mkv"
            encode(loop, clip)
        window = args.window or size
        for variant in args.essais:
            shot = work / f"suite-{index:04d}-{variant}.ppm"
            try:
                shots = run_player(args.kirari, clip, shot, window, TRIALS[variant], count=suite["images"],
                                   start=suite["debut"], at=0.5)
            except RuntimeError as error:
                print(f"{suite['nom']}, {variant} : {error}", file=sys.stderr)
                rows.append(("suite", suite["nom"], f"{variant} (échec)", None, None, None, None, None))
                continue
            variance, toggles = flicker([emitter_of(capture(s)) for s in shots])
            rows.append(("suite", suite["nom"], variant, None, None, None, variance, toggles))


def text(value, percent=True):
    if value is None:
        return "-"
    return f"{100 * value:.2f}" if percent else f"{value:.5f}"


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("labels", nargs="?")
    parser.add_argument("--kirari", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--essais", default="halo,spark,cap,tous",
                        help="variantes en plus du défaut : halo, spark, cap, tous")
    parser.add_argument("--window", help="taille de la fenêtre WxH (défaut : celle de l'image)")
    parser.add_argument("--garder", action="store_true", help="garde les sources et les captures dans --out")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    if args.self_test:
        return self_test()
    if not args.labels or args.kirari is None or args.out is None:
        parser.error("ETIQUETTES.toml, --kirari et --out sont attendus")
    args.essais = ["defaut"] + [v for v in args.essais.split(",") if v and v != "defaut"]
    unknown = [v for v in args.essais if v not in TRIALS]
    if unknown:
        parser.error(f"essai inconnu : {', '.join(unknown)}")
    if args.window:
        args.window = tuple(int(v) for v in args.window.lower().split("x"))
    images, suites = read_labels(args.labels)
    args.out.mkdir(parents=True, exist_ok=True)
    work = args.out / "travail" if args.garder else Path(tempfile.mkdtemp(prefix="eclats-banc-"))
    work.mkdir(parents=True, exist_ok=True)
    rows = []
    try:
        bench_images(args, images, work, rows)
        bench_suites(args, suites, work, rows)
    finally:
        if not args.garder:
            shutil.rmtree(work, ignore_errors=True)
    header = "genre\tnom\tvariante\tsurface E>0,5 %\tlumière E>0,5 %\timage E>0,5 %\tvariance E\tbascules %"
    lines = [header] + ["\t".join([kind, name, variant, text(s), text(l), text(a), text(v, False), text(t)])
                        for kind, name, variant, s, l, a, v, t in rows]
    (args.out / "resume.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


# --- Essais du script ---


def self_test():
    raw = np.zeros((20, 40, 3))
    raw[2:6, 2:6, 0] = 1.0   # une lumière
    raw[10, 30, 2] = 0.8     # une étincelle
    emitter = emitter_of(raw)
    assert emitter[3, 3] == 1.0 and emitter[10, 30] == 0.8 and emitter[0, 0] == 0.0
    rects = [{"classe": "lumiere", "nom": "", "rect": (4, 4, 8, 8)},
             {"classe": "surface", "nom": "", "rect": (40, 0, 20, 20)}]
    # Une image de 80 x 40 dans une fenêtre de 40 x 20 : tout est divisé par deux.
    parts = class_parts(emitter, rects, (80, 40))
    assert parts["lumiere"] == 1.0, parts
    assert parts["surface"] == 0.0, parts
    assert placed((0, 0, 80, 40), (80, 40), (40, 40)) == (0, 10, 40, 30)  # bandes en haut et en bas
    still = [emitter, emitter.copy()]
    assert flicker(still) == (0.0, 0.0)
    blink = [emitter, np.zeros_like(emitter)]
    variance, toggles = flicker(blink)
    assert variance > 0.0 and abs(toggles - (17 / 800)) < 1e-9, (variance, toggles)
    white = hdr.nits_to_pq(np.full((1, 1, 3), SURFACE_WHITE))
    assert abs(pq_to_sdr(white)[0, 0, 0] - 1.0) < 1e-3
    with tempfile.TemporaryDirectory() as tmp:
        labels = Path(tmp) / "e.toml"
        labels.write_text('[[image]]\nfichier = "a.pq.ppm"\n[[image.rect]]\nclasse = "lumière"\n'
                          'x = 1\ny = 2\nl = 3\nh = 4\n[[suite]]\nfichiers = ["a.pq.ppm", "b.pq.ppm"]\n',
                          encoding="utf-8")
        images, suites = read_labels(labels)
        assert images[0]["rects"][0] == {"classe": "lumiere", "nom": "", "rect": (1, 2, 3, 4)}
        assert len(suites[0]["fichiers"]) == 2 and suites[0]["images"] == 24
    print("eclats_banc : essais du script réussis")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
