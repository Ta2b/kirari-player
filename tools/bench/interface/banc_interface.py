#!/usr/bin/env python3
"""Banc de l'interface (chantier interface, lot 0) : la réactivité du lecteur pendant que la chaîne tourne.

Chaque scénario est un lancement de 20 s au plus (règle de docs/bancs.md), piloté par --keys, mesuré par
--stats. Le même scénario rejoué sur deux binaires ou deux réglages se compare ligne à ligne.

  python3 -I tools/bench/interface/banc_interface.py --kirari=CHEMIN --video=EPISODE.mkv --sortie=DOSSIER
      [--start=SECONDES] [--tours=3] [--scenarios=repos,barre,...] [-- OPTIONS DU LECTEUR]
  python3 -I tools/bench/interface/banc_interface.py --resume DOSSIER
  python3 -I tools/bench/interface/banc_interface.py --selftest

Les scénarios :
  repos       lecture sans toucher à rien : la référence du coût par image ;
  barre       la souris passe sur la barre toutes les 250 ms : le coût de l'interface visible ;
  menu        le menu des réglages ouvert, parcouru à la molette, fermé ;
  seek        cinq sauts en avant (flèche droite) : de la touche à l'image d'arrivée ;
  taille      la fenêtre redimensionnée toutes les 500 ms ;
  pleinecran  quatre bascules du plein écran.

Ce que le résumé donne, par scénario (médiane, p95 et pire des tours) :
  premiere_image_ms  du lancement à la première présentation (le démarrage, ouverture du fichier comprise) ;
  entree_ms          d'une entrée (souris, touche) à la présentation qui la montre (colonne input_us) ;
  seek_ms            d'une touche de saut à la première image neuve de l'autre côté ;
  rendu_neuve_ms     temps de composition d'une image neuve (render_us), interface comprise quand elle est là ;
  rendu_taille_ms    temps d'une présentation à une nouvelle taille (« t » dans why) ;
  trou_max_ms        le plus long intervalle entre deux présentations : ce que l'œil voit comme un gel ;
  perdues            images manquées ou sautées pendant le scénario.

Les horloges : host_us de --stats est l'horloge monotone du système (steady_clock), la même que
time.monotonic() de Python sous Linux et sous Windows ; le lancement se date donc sur la même échelle.
"""
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

SECONDS = 20
SCENARIOS = {
    "repos": [],
    "barre": [f"{4 + i * 0.25:.2f}:mouse={0.2 + 0.6 * (i % 20) / 20:.2f}x0.95" for i in range(48)],
    "menu": ["4:p"] + [f"{5 + i * 0.5:.1f}:wheel={-1 if i % 4 < 2 else 1}" for i in range(16)] + ["14:p"],
    "seek": [f"{4 + i * 3}:Right" for i in range(5)],
    "taille": [f"{4 + i * 0.5:.1f}:size={1280 if i % 2 == 0 else 960}x{720 if i % 2 == 0 else 540}"
               for i in range(24)],
    "pleinecran": [f"{4 + i * 3}:f" for i in range(4)],
}
RUN_NAME = re.compile(r"[a-z]+-tour\d+\.tsv")  # pas les .gpu.tsv que --stats écrit à côté
SEEK_JUMP_US = 2_000_000  # un saut : le pts avance d'au moins 2 s de plus que l'horloge
SEEK_WINDOW_US = 3_000_000  # et l'image d'arrivée paraît dans les 3 s qui suivent la touche


def percentile(values, p):
    if not values:
        return math.nan
    ordered = sorted(values)
    rank = (len(ordered) - 1) * p / 100.0
    low, high = math.floor(rank), math.ceil(rank)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def read_stats(path):
    with open(path, encoding="utf-8") as handle:
        header = handle.readline().rstrip("\n").split("\t")
        if "input_us" not in header:
            raise ValueError(f"{path} : pas de colonne input_us (lecteur d'avant le lot 0)")
        rows = []
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) == len(header):
                rows.append(dict(zip(header, fields)))
    return rows


def measure(rows, launched_us=None):
    """Les mesures d'un passage, à partir des lignes de --stats."""
    num = lambda row, key: int(row[key])  # noqa: E731
    out = {}
    if not rows:
        return out
    if launched_us is not None:
        out["premiere_image_ms"] = [(num(rows[0], "host_us") - launched_us) / 1000]
    out["entree_ms"] = [num(r, "input_us") / 1000 for r in rows if num(r, "input_us") > 0]
    out["rendu_neuve_ms"] = [num(r, "render_us") / 1000 for r in rows if r["fresh"] == "1"]
    out["rendu_taille_ms"] = [num(r, "render_us") / 1000 for r in rows if "t" in r["why"]]
    hosts = [num(r, "host_us") for r in rows]
    out["trou_max_ms"] = [max((b - a for a, b in zip(hosts, hosts[1:])), default=0) / 1000]
    lost = lambda r: num(r, "missing") + num(r, "dropped")  # noqa: E731
    out["perdues"] = [lost(rows[-1]) - lost(rows[0])]
    # Le saut : l'entrée vue par input_us date la touche ; l'arrivée est la première image neuve, dans les
    # SEEK_WINDOW_US, dont le pts a avancé d'au moins SEEK_JUMP_US de plus que le temps écoulé (la lecture
    # seule ne compte pas).
    seeks = []
    fresh = [r for r in rows if r["fresh"] == "1"]
    pressed = [num(r, "host_us") - num(r, "input_us") for r in rows if num(r, "input_us") > 0]
    for key_us in pressed:
        before = [r for r in fresh if num(r, "host_us") <= key_us]
        if not before:
            continue
        origin_pts, origin_host = num(before[-1], "pts_us"), num(before[-1], "host_us")
        jumped = lambda r: (num(r, "pts_us") - origin_pts) - (num(r, "host_us") - origin_host) >= SEEK_JUMP_US  # noqa: E731
        after = next((r for r in fresh if key_us < num(r, "host_us") <= key_us + SEEK_WINDOW_US and jumped(r)),
                     None)
        if after is not None:
            seeks.append((num(after, "host_us") - key_us) / 1000)
    out["seek_ms"] = seeks
    return out


def summary_line(name, values):
    if not values:
        return f"  {name:18} —"
    return (f"  {name:18} médiane {statistics.median(values):8.1f}   p95 {percentile(values, 95):8.1f}"
            f"   pire {max(values):8.1f}   (n={len(values)})")


def summarize(folder):
    lines = []
    for scenario in SCENARIOS:
        merged = {}
        runs = sorted(f for f in os.listdir(folder) if RUN_NAME.fullmatch(f) and f.startswith(scenario + "-"))
        for run in runs:
            launched = None
            mark = os.path.join(folder, run[:-4] + ".lancement")
            if os.path.exists(mark):
                with open(mark, encoding="utf-8") as handle:
                    launched = int(handle.read().strip())
            for key, values in measure(read_stats(os.path.join(folder, run)), launched).items():
                merged.setdefault(key, []).extend(values)
        if not runs:
            continue
        lines.append(f"{scenario} ({len(runs)} tours)")
        for key in ("premiere_image_ms", "entree_ms", "seek_ms", "rendu_neuve_ms", "rendu_taille_ms",
                    "trou_max_ms", "perdues"):
            lines.append(summary_line(key, merged.get(key, [])))
    return "\n".join(lines)


def run(kirari, video, folder, start, rounds, chosen, extra):
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "contexte.txt"), "w", encoding="utf-8") as handle:
        version = subprocess.run([kirari, "--version"], capture_output=True, text=True, check=False)
        handle.write(f"date : {time.strftime('%Y-%m-%dT%H:%M:%S')}\nkirari : {version.stdout.strip()}\n"
                     f"vidéo : {os.path.basename(video)} à {start} s\noptions : {' '.join(extra)}\n")
    data = tempfile.mkdtemp(prefix="banc-interface-")
    try:
        for tour in range(1, rounds + 1):
            for scenario in chosen:
                base = os.path.join(folder, f"{scenario}-tour{tour}")
                command = [kirari, "play", video, f"--start={start}", f"--seconds={SECONDS}", "--mute",
                           "--no-resume", "--window=1280x720", f"--data-dir={data}", f"--stats={base}.tsv"]
                if SCENARIOS[scenario]:
                    command.append("--keys=" + ",".join(SCENARIOS[scenario]))
                command += extra
                launched_us = time.monotonic_ns() // 1000
                with open(base + ".log", "w", encoding="utf-8") as log:
                    code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                          check=False).returncode
                with open(base + ".lancement", "w", encoding="utf-8") as mark:
                    mark.write(str(launched_us))
                print(f"{scenario} tour {tour} : code {code}", flush=True)
    finally:
        shutil.rmtree(data, ignore_errors=True)
    print(summarize(folder))


def selftest():
    header = ["seq", "host_us", "pts_us", "fresh", "render_us", "why", "missing", "dropped", "input_us"]
    rows = [
        [1, 1_000_000, 0, 1, 2000, "i", 0, 0, 0],
        [2, 1_041_000, 41_000, 1, 2500, "i", 0, 0, 0],
        [3, 1_050_000, 41_000, 0, 3000, "u", 0, 0, 8000],       # touche à 1 042 000
        [4, 1_200_000, 5_041_000, 1, 2600, "i", 1, 0, 0],       # arrivée du saut : 158 ms
        [5, 1_300_000, 5_082_000, 1, 9000, "it", 1, 0, 0],
    ]
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "seek-tour1.tsv")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("\t".join(header) + "\n")
            for row in rows:
                handle.write("\t".join(str(v) for v in row) + "\n")
        got = measure(read_stats(path), launched_us=500_000)
        assert got["premiere_image_ms"] == [500.0], got
        assert got["entree_ms"] == [8.0], got
        assert got["seek_ms"] == [158.0], got
        assert got["rendu_taille_ms"] == [9.0], got
        assert got["trou_max_ms"] == [150.0], got
        assert got["perdues"] == [1], got
        with open(os.path.join(folder, "seek-tour1.lancement"), "w", encoding="utf-8") as mark:
            mark.write("500000")
        assert "seek (1 tours)" in summarize(folder)
    print("banc_interface : auto-test réussi")


def main(argv):
    if argv[:1] == ["--selftest"]:
        selftest()
        return 0
    if argv[:1] == ["--resume"] and len(argv) == 2:
        print(summarize(argv[1]))
        return 0
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    own = argv[:argv.index("--")] if "--" in argv else argv
    options = dict(a[2:].split("=", 1) for a in own if a.startswith("--") and "=" in a)
    if not {"kirari", "video", "sortie"} <= options.keys():
        print(__doc__, file=sys.stderr)
        return 2
    chosen = options.get("scenarios", ",".join(SCENARIOS)).split(",")
    unknown = [s for s in chosen if s not in SCENARIOS]
    if unknown:
        print(f"scénarios inconnus : {', '.join(unknown)}", file=sys.stderr)
        return 2
    run(options["kirari"], options["video"], options["sortie"], options.get("start", "120"),
        int(options.get("tours", "3")), chosen, extra)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
