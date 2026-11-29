"""Prépare et compare la variante D1 qui partage les prises de l'agrandissement."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

from bench import essai_exclusif, samples
from bench_chain import (D1_BAND_COUNT, D1_BAND_ROWS, H, MASK, W, compile_kernel, load_plan,
                         open_execution, sha)
from bench_d1 import quality
from d1_quad import prepare_d1_stripe_quad


LABEL = "b4_warp_band"
TILE = 8


def assemble(reference, destination):
    spec, _, _, _ = load_plan(reference)
    current = spec["noyaux"].get(LABEL)
    if destination.exists() or current is None or current["entree"] != "prepare_d1_stripe":
        raise ValueError("La variante attend un nouveau dossier et le témoin D1 par bandes")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix="rife-d1-quad-") as root:
        out = Path(root) / "paquet"
        shutil.copytree(reference, out)
        groups = (W // 2 + 1) * (D1_BAND_ROWS // 2 + 1)
        grid = ((groups + TILE - 1) // TILE, 1, 1)
        constants = dict(H=H, W=W, TILE=TILE, ROWS=D1_BAND_ROWS)
        meta = compile_kernel(out, spec["arch"], LABEL, prepare_d1_stripe_quad, constants, grid)
        if meta["fichier"] != current["fichier"] or meta["pointeurs_utiles"] != current["pointeurs_utiles"]:
            raise ValueError("ABI du noyau différente du témoin")
        plan = out / "plan.tsv"
        lines = plan.read_text().splitlines()
        (index,) = (i for i, line in enumerate(lines) if line.startswith(f"kernel\t{LABEL}\t"))
        row = ("kernel", LABEL, meta["fichier"], meta["entree"], grid[0], meta["threads"], meta["partage"], *grid[1:])
        lines[index] = "\t".join(map(str, row))
        plan.write_text("\n".join(lines) + "\n")
        manifest = out / "SHA256SUMS"
        names = [line.split("  ", 1)[1] for line in manifest.read_text().splitlines()]
        manifest.write_text("".join(f"{sha(out / name)}  {name}\n" for name in sorted(names)))
        load_plan(out)
        digest = sha(manifest)
        out.rename(destination)
    print(f"{spec['arch']} · {grid[0]} blocs par bande · {digest} · {destination}", flush=True)


def compare(reference, candidate, fixtures, passes):
    ref, _, _, ops = load_plan(reference)
    got, _, _, trial_ops = load_plan(candidate)
    if (ops != trial_ops or ref["modele_sha256"] != got["modele_sha256"] or ref["arch"] != got["arch"]
            or got["noyaux"][LABEL]["entree"] != "prepare_d1_stripe_quad"):
        raise ValueError("Les variantes doivent conserver la même séquence, le modèle et l'architecture")
    bands = [i for i, (label, _) in enumerate(ops) if label == LABEL]
    if len(bands) != D1_BAND_COUNT:
        raise ValueError("Le banc attend les huit bandes D1")
    start, stop = bands[0], bands[-1] + 2
    scratch_elements = W * (D1_BAND_ROWS + 1) * 28
    with essai_exclusif():
        for fixture in fixtures:
            with (open_execution(reference, fixture) as (torch, baseline, run_ref, _),
                  open_execution(candidate, fixture) as (_, trial, run_trial, _)):
                for run in (run_ref, run_trial):
                    run(0, start)
                bands_quality = []
                for i in bands:
                    for run in (run_ref, run_trial):
                        run(i, i + 1)
                    packed_ref, packed_got = (t["b4_entree"][:scratch_elements] for t in (baseline, trial))
                    skip = W * 28 if i == start else 0
                    bands_quality.append(quality(torch, packed_got[skip:], packed_ref[skip:]))
                    for run in (run_ref, run_trial):
                        run(i + 1, i + 2)
                for run in (run_ref, run_trial):
                    run(stop)
                end = {name: quality(torch, trial[name], baseline[name]) for name in ("first", ref["flot"], MASK)}
                print(json.dumps({"fixture": str(fixture), "bandes": bands_quality, "final": end}), flush=True)
                if any(item["diff_fp16"] for item in [*bands_quality, *end.values()]):
                    raise RuntimeError("La variante à prises partagées doit conserver tous les codes FP16")
                if not passes:
                    continue
                for label, begin, last in (("d1", start, stop), ("graphe_nouveau_b", 4, None)):
                    times = {"natif_triton": [], "carres_2x2": []}
                    for name, run in (("natif_triton", run_ref), ("carres_2x2", run_trial),
                                      ("carres_2x2", run_trial), ("natif_triton", run_ref)):
                        times[name].append(samples(torch, lambda: run(begin, last), passes))
                    print(json.dumps({"perimetre": label, "rejeu_abba_ms": times}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="job", required=True)
    builder = commands.add_parser("assembler")
    builder.add_argument("reference", type=Path)
    builder.add_argument("destination", type=Path)
    bench = commands.add_parser("mesurer")
    bench.add_argument("reference", type=Path)
    bench.add_argument("candidate", type=Path)
    bench.add_argument("fixtures", type=Path, nargs="+")
    bench.add_argument("--passes", type=int, default=24)
    args = parser.parse_args()
    if args.job == "assembler":
        assemble(args.reference, args.destination)
    else:
        if args.passes < 0:
            parser.error("Nombre de passes invalide")
        compare(args.reference, args.candidate, args.fixtures, args.passes)
