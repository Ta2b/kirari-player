"""Essaie un partage des activations entre les 64 sorties des résidus de RIFE D2."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

from bench import essai_exclusif, samples
from bench_chain import FLOW, MASK, compile_kernel, load_plan, open_execution, sha
from bench_d1 import quality
from ifblock import conv


HEIGHT, WIDTH = 136, 240
GRID = (HEIGHT * WIDTH // 32, 1, 1)
ELEMENTS = HEIGHT * WIDTH * 64
KERNEL = "b3_residual"
CONSTANTS = dict(H=HEIGHT, W=WIDTH, CIN=64, COUT=64, STRIDE=1, SKIP=True,
                 HEAD=False, TILE=32, K=32, N=64)


def assemble(reference, destination):
    spec, _, _, _ = load_plan(reference)
    origin = spec["noyaux"][KERNEL]
    if (destination.exists() or spec["format_banc"] or tuple(origin["grille"]) != (1020, 2, 1)
            or origin["pointeurs_utiles"] != 5):
        raise ValueError("Le témoin D2 N32 et une nouvelle destination sont requis")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix="rife-residu-n64-") as directory:
        out = Path(directory) / "paquet"
        shutil.copytree(reference, out)
        module = compile_kernel(out, spec["arch"], KERNEL, conv, CONSTANTS, GRID)
        if module["fichier"] != origin["fichier"] or module["pointeurs_utiles"] != origin["pointeurs_utiles"]:
            raise ValueError("ABI du noyau différente du témoin")
        plan = out / "plan.tsv"
        lines = plan.read_text().splitlines()
        (index,) = (i for i, line in enumerate(lines) if line.startswith(f"kernel\t{KERNEL}\t"))
        lines[index] = "\t".join(map(str, ("kernel", KERNEL, module["fichier"], module["entree"],
                                             GRID[0], module["threads"], module["partage"], *GRID[1:])))
        plan.write_text("\n".join(lines) + "\n")
        checksum = out / "SHA256SUMS"
        names = [line.split("  ", 1)[1] for line in checksum.read_text().splitlines()]
        checksum.write_text("".join(f"{sha(out / file)}  {file}\n" for file in sorted(names)))
        load_plan(out)
        out.rename(destination)
    print(f"{spec['arch']} · mêmes poids, une CTA pour 64 canaux · {destination}", flush=True)


def compare(reference, candidate, fixtures, passes):
    ref, _, _, plan = load_plan(reference)
    got, _, _, trial_plan = load_plan(candidate)
    if ref["modele_sha256"] != got["modele_sha256"] or ref["arch"] != got["arch"] or plan != trial_plan:
        raise ValueError("Le candidat doit conserver l'identité et la séquence de son témoin")
    if tuple(got["noyaux"][KERNEL]["grille"]) != GRID:
        raise ValueError("Le binôme doit utiliser les tuiles N32 et N64 prévues")
    runs = [i for i, (label, _) in enumerate(plan) if label == KERNEL]
    if len(runs) != 8 or runs != list(range(runs[0], runs[0] + 8)):
        raise ValueError("Les huit blocs résiduels doivent être consécutifs")
    start = runs[0]
    if plan[start - 1][0] != "b3_second":
        raise ValueError("La seconde convolution doit initialiser la première activation")

    with essai_exclusif():
        for fixture in fixtures:
            with (open_execution(reference, fixture) as (torch, baseline, run_ref, _),
                  open_execution(candidate, fixture) as (_, trial, run_trial, _)):
                run_ref(0, start)
                run_trial(0, start)
                checks = []
                for i in runs:
                    name = plan[i][1][-1]
                    run_ref(i, i + 1)
                    run_trial(i, i + 1)
                    checks.append(quality(torch, trial[name][:ELEMENTS], baseline[name][:ELEMENTS]))
                stop = runs[-1] + 1
                run_ref(stop)
                run_trial(stop)
                final = {name: quality(torch, trial[name], baseline[name]) for name in (FLOW, MASK)}
                print(json.dumps({"fixture": str(fixture), "residus": checks, "mouvement": final}), flush=True)
                if any(row["rms"] > 0.00001 or row["max"] > 0.002 for row in checks + list(final.values())):
                    raise RuntimeError("Le candidat dépasse la tolérance du graphe")
                if not passes:
                    continue

                run_ref(0, start - 1)
                run_trial(0, start - 1)
                # La descente commune restaure l'entrée avant chaque série des huit résidus.
                def abba(label, first, last=None):
                    times = {"N32": [], "N64": []}
                    for variant in ("N32", "N64", "N64", "N32"):
                        call = run_ref if variant == "N32" else run_trial
                        times[variant].append(samples(torch, lambda: call(first, last), passes))
                    print(json.dumps({"perimetre": label, "rejeu_abba_ms": times}), flush=True)

                abba("seconde_descente_et_huit_residus_D2", start - 1, stop)
                abba("graphe_nouveau_b", 4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="job", required=True)
    build = commands.add_parser("assembler")
    build.add_argument("reference", type=Path)
    build.add_argument("destination", type=Path)
    gpu = commands.add_parser("mesurer")
    gpu.add_argument("reference", type=Path)
    gpu.add_argument("candidat", type=Path)
    gpu.add_argument("fixtures", nargs="+", type=Path)
    gpu.add_argument("--passes", type=int, default=24)
    args = parser.parse_args()
    if args.job == "assembler":
        assemble(args.reference, args.destination)
    else:
        if args.passes < 0:
            parser.error("Nombre de passes invalide")
        compare(args.reference, args.candidat, args.fixtures, args.passes)
