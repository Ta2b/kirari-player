#!/usr/bin/env python3
"""Banc ABBA de moteurs sérialisés (TensorRT ou TensorRT-RTX), avec témoin de dérive.

Chaque variante est un moteur et l'outil qui le rejoue (trtexec ou tensorrt_rtx). Les passages suivent
A B B A, puis B A A B, … sur --series séries, un processus neuf à chaque passage. Le témoin rejoue A deux
fois de suite au début et à la fin : son écart dit ce que vaut le banc (dérive thermique, horloges).
Une précharge de --prechauffe secondes, jetée, précède tout : sur RTX 4070 Ti, les premières passes d'une
séance tournent environ 0,9 ms plus lentement avant que la carte ne se stabilise.

  python3 tools/bench/trt_abba.py --a trtexec:plan_a.engine --b tensorrt_rtx:plan_b.engine \
      --sortie ~/kirari-reports/abba-span --series 3 --duree 10

Sortie : un journal par passage, mesures.tsv (variante, série, médiane et p90 du temps GPU en ms,
horloge SM, température) et resume.txt. Le banc est déclaré inexploitable si le témoin dérive de plus
de --derive-max pour cent. Les horloges sont relevées, jamais forcées par le banc ; le mode éco
(tools/bench/mode_eco.sh) les plafonne, et resume.txt dit le mode.
"""

import argparse
import re
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path

GPU_TIME = re.compile(r"GPU Compute Time:.*?median = ([0-9.]+) ms.*?percentile\(90%\) = ([0-9.]+) ms")


def parse_variant(text):
    tool, sep, engine = text.partition(":")
    if not sep or not engine:
        raise argparse.ArgumentTypeError(f"variante « {text} » : outil:moteur attendu")
    return tool, Path(engine).expanduser()


def gpu_state():
    query = "clocks.sm,temperature.gpu,power.draw"
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10, check=True).stdout
        sm, temp, power = (v.strip() for v in out.splitlines()[0].split(","))
        return sm, temp, power
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return "?", "?", "?"


def pc_mode():
    """Le mode du poste (tools/bench/mode_eco.sh) : deux mesures de modes différents ne se comparent pas."""
    try:
        return Path("/run/kirari-eco/mode").read_text(encoding="utf-8").strip()
    except OSError:
        return "normal"


def run_once(variant, args, log):
    tool, engine = variant
    cmd = [tool, f"--loadEngine={engine}", "--useSpinWait", "--noDataTransfers",
           f"--warmUp={args.chauffe * 1000}", f"--duration={args.duree}", *args.extra]
    before = gpu_state()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    log.write_text(" ".join(cmd) + "\n\n" + proc.stdout + proc.stderr, encoding="utf-8")
    found = GPU_TIME.search((proc.stdout + proc.stderr).replace("\n", " "))
    if proc.returncode != 0 or not found:
        sys.exit(f"échec du passage, voir {log}")
    return float(found.group(1)), float(found.group(2)), before


def order(series):
    return ["A", "B", "B", "A"] if series % 2 == 0 else ["B", "A", "A", "B"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--a", type=parse_variant, required=True)
    p.add_argument("--b", type=parse_variant, required=True)
    p.add_argument("--sortie", type=Path, required=True)
    p.add_argument("--series", type=int, default=3)
    p.add_argument("--duree", type=int, default=10, help="secondes mesurées par passage")
    p.add_argument("--chauffe", type=int, default=2, help="secondes de chauffe par passage")
    p.add_argument("--prechauffe", type=int, default=45,
                   help="secondes de charge jetées avant le premier témoin (la carte gagne ~0,9 ms après)")
    p.add_argument("--derive-max", type=float, default=2.0, help="écart maximal du témoin, en pour cent")
    p.add_argument("extra", nargs="*", help="options ajoutées à chaque passage (après --)")
    args = p.parse_args()
    out = args.sortie.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    variants = {"A": args.a, "B": args.b}
    rows, medians = [], {"A": [], "B": []}
    if args.prechauffe > 0:
        warm = argparse.Namespace(**{**vars(args), "duree": args.prechauffe})
        run_once(variants["A"], warm, out / "prechauffe.log")
    plan = [("témoin", "A")] * 2 + [(s, v) for s in range(args.series) for v in order(s)] + [("témoin", "A")] * 2
    for index, (series, name) in enumerate(plan):
        median, p90, (sm, temp, power) = run_once(variants[name], args, out / f"{index:02d}-{name}.log")
        rows.append((name, series, median, p90, sm, temp, power))
        if series != "témoin":
            medians[name].append(median)
        print(f"{index + 1}/{len(plan)} {name} série {series} : {median:.3f} ms (SM {sm} MHz, {temp} °C)")
    with (out / "mesures.tsv").open("w", encoding="utf-8") as f:
        f.write("variante\tsérie\tmédiane_ms\tp90_ms\tsm_mhz\ttemp_c\tpuissance_w\n")
        f.writelines("\t".join(str(v) for v in row) + "\n" for row in rows)
    control = [r[2] for r in rows if r[1] == "témoin"]
    head, tail = statistics.mean(control[:2]), statistics.mean(control[2:])
    drift = abs(tail - head) / head * 100
    a, b = statistics.median(medians["A"]), statistics.median(medians["B"])
    spread = {k: (max(v) - min(v)) / statistics.median(v) * 100 for k, v in medians.items()}
    lines = [
        f"date : {datetime.now().isoformat(timespec='seconds')}",
        f"mode PC : {pc_mode()}",
        f"A : {args.a[0]} {args.a[1].name}", f"B : {args.b[0]} {args.b[1].name}",
        f"A médiane {a:.3f} ms (étendue {spread['A']:.1f} %), B médiane {b:.3f} ms (étendue {spread['B']:.1f} %)",
        f"B contre A : {(b - a) / a * 100:+.1f} %",
        f"témoin : {head:.3f} → {tail:.3f} ms, dérive {drift:.1f} % (seuil {args.derive_max} %)",
        "verdict : " + ("exploitable" if drift <= args.derive_max else "INEXPLOITABLE, dérive du témoin"),
    ]
    (out / "resume.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if drift <= args.derive_max else 1


if __name__ == "__main__":
    sys.exit(main())
