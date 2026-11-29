"""Ventile le temps d’un réseau SPAN résident par étape Vulkan."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "zml"))
from serie import essai_exclusif


def statistics(values):
    ordered = sorted(values)
    return {"mediane_us": median(ordered), "p95_us": ordered[math.ceil(.95 * len(ordered)) - 1]}


def measurements(log, launches, count, instrumented):
    totals, stages, cycles = {}, defaultdict(dict), defaultdict(int)
    for line in log.read_text().splitlines():
        row = line.split("\t")
        if row[0].startswith("gpu_us_"):
            passage = int(row[0].removeprefix("gpu_us_"))
            totals[passage, cycles[passage]] = float(row[1])
            cycles[passage] += 1
        elif row[0] == "stage_us":
            passage, cycle, index = map(int, row[1:4])
            if launches[index] != row[4] or index in stages[passage, cycle]:
                raise ValueError(f"Étape inattendue à l’index {index}")
            stages[passage, cycle][index] = float(row[5])
    if cycles != {1: count, 2: count} or (set(totals) if instrumented else set()) != set(stages):
        raise ValueError("Horodatages du réseau incomplets")
    rows = []
    for key, stage in stages.items():
        values = [stage[index] for index in range(len(launches))]
        if not math.isclose(sum(values), totals[key], rel_tol=3e-5, abs_tol=.05):
            raise ValueError("Somme des étapes différente du temps du réseau")
        rows.append(values)
    return list(totals.values()), rows


def read_launches(package):
    return [line.split("\t")[1] for line in (package / "plan.tsv").read_text().splitlines()
            if line.startswith("launch\t")]


def run(args, folder, tag, package, launches, instrumented=False):
    output = folder / "sortie.f16"
    log = args.sortie / f"{tag}.log"
    command = [args.banc, "--balanced", package, args.capture, output, str(args.iterations)]
    if instrumented:
        command.append("--stages")
    with log.open("w") as report:
        subprocess.run(command, stdout=report, stderr=subprocess.STDOUT, check=True, timeout=120)
    if output.stat().st_size != 3 * 2160 * 3840 * 2:
        raise ValueError("Sortie SPAN incomplète")
    with output.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    times, stages = measurements(log, launches, args.iterations, instrumented)
    return times, stages, digest


def profile(args, folder, tag, package):
    launches = read_launches(package)
    totals = {"normal": [], "étapes": []}
    rows = []
    expected = None
    for index, instrumented in enumerate((False, True, True, False), 1):
        times, intervals, digest = run(args, folder, f"{tag}-{index}", package, launches, instrumented)
        if expected is not None and expected != digest:
            raise ValueError("Sorties SPAN différentes avec et sans horodatage")
        expected = digest
        totals["étapes" if instrumented else "normal"].extend(times)
        rows.extend(intervals)

    grouped = defaultdict(list)
    for frame in rows:
        sums = defaultdict(float)
        for name, us in zip(launches, frame, strict=True):
            sums[name] += us
        for name, us in sums.items():
            grouped[name].append(us)
    return {
        "réseau": {mode: statistics(samples) for mode, samples in totals.items()},
        "groupes": {name: statistics(samples) for name, samples in grouped.items()},
        "étapes": [dict(noyau=name, **statistics(samples))
                   for name, samples in zip(launches, zip(*rows), strict=True)],
        "sortie_sha256": expected,
    }


def compare(args, folder, packages, results):
    first, second = args.comparer
    if results[first]["sortie_sha256"] != results[second]["sortie_sha256"]:
        raise ValueError("La variante change la sortie SPAN FP16")
    entries = {name: [] for name in (first, second)}
    launches = {name: read_launches(packages[name]) for name in entries}
    for index, name in enumerate((first, second, second, first), 1):
        times, _, digest = run(args, folder, f"ABBA-{index}-{name}", packages[name], launches[name])
        if digest != results[first]["sortie_sha256"]:
            raise ValueError(f"Sortie non reproductible pour {name}")
        entries[name].append(statistics(times))
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("banc", type=Path)
    parser.add_argument("capture", type=Path)
    parser.add_argument("sortie", type=Path)
    parser.add_argument("--cas", nargs=2, metavar=("NOM", "PAQUET"), action="append", required=True)
    parser.add_argument("--comparer", nargs=2, metavar=("TÉMOIN", "CANDIDAT"),
                        help="Mesurer aussi les deux plans en ABBA sans horodatage intermédiaire")
    parser.add_argument("--iterations", type=int, default=48)
    args = parser.parse_args()
    if not 0 < args.iterations <= 200 or any(not re.fullmatch(r"[a-zA-Z0-9-]+", name) for name, _ in args.cas):
        parser.error("Nom simple et nombre d'itérations de 1 à 200 attendus")
    packages = {name: Path(path) for name, path in args.cas}
    if len(packages) != len(args.cas) or (args.comparer and
            (len(set(args.comparer)) != 2 or not set(args.comparer) <= packages.keys())):
        parser.error("Cas uniques et comparaison entre deux cas déclarés attendus")
    args.sortie.mkdir(parents=True, exist_ok=True)
    with essai_exclusif(), tempfile.TemporaryDirectory(dir="/dev/shm", prefix="kirari-slang-etapes-") as temp:
        folder = Path(temp)
        report = {name: profile(args, folder, name, package) for name, package in packages.items()}
        (args.sortie / "rapport.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        if args.comparer:
            abba = compare(args, folder, packages, report)
            (args.sortie / "abba.json").write_text(json.dumps(abba, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({name: result["réseau"] for name, result in report.items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
