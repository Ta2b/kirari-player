"""Compare les résidus par paires dans les graphes RIFE 4.25 et 4.22 Lite."""

import argparse
import json
import math
from pathlib import Path
import shutil
import tempfile

from bench import essai_exclusif, samples
from bench_chain import (CHANNELS, FLOW, H, LITE_FLOW, MASK, SCALES, W, compile_kernel, load_plan,
                         open_execution, sha, warped_rgb)
from bench_d1 import quality
from bench_lite import GEOMETRY
from d2 import d2_entry_partitioned
from residual_pairs import rife_residual_pairs, rife_residual_pairs_fine


def targets(flow, fine=None):
    if fine:
        d2 = "b2" if flow == LITE_FLOW else "b3"
        for block, label, scale, channels in (("d2", d2, 2, 64), ("d1", "b4", 1, 32)):
            if fine != "deux" and fine != block:
                continue
            h, w = H // (4 * scale), W // (4 * scale)
            yield f"{label}_residual", dict(H=h, W=w, C=channels), ((h * w + 31) // 32, 1, 1)
        return
    geometry = GEOMETRY[:2] if flow == LITE_FLOW else zip(SCALES[:3], CHANNELS[:3], strict=True)
    for index, (scale, channels) in enumerate(geometry):
        h, w = H // (4 * scale), W // (4 * scale)
        yield f"b{index}_residual", dict(H=h, W=w, C=channels), ((h * w + 31) // 32, channels // 32, 1)


def check_comparable(reference, candidate, d2_partition=False, fine=None):
    ref, buffers, views, launches = load_plan(reference)
    got, out_buffers, out_views, out_launches = load_plan(candidate)
    if (buffers != out_buffers or views != out_views or launches != out_launches
            or ref["noyaux"].keys() != got["noyaux"].keys()):
        raise ValueError("Le plan candidat change l'enchaînement de la référence")
    expected = {label for label, _, _ in targets(ref["flot"], fine)}
    if d2_partition:
        expected.add("b2_entry")
    changed = {label for label in ref["noyaux"] if ref["noyaux"][label] != got["noyaux"][label]}
    if (changed != expected
            or any(ref[key] != got[key] for key in ("arch", "modele_sha256", "poids", "flot"))):
        raise ValueError("Le candidat change des modules en dehors des substitutions demandées")
    different_binaries = {got["noyaux"][label]["fichier"] for label in expected}
    if any(sha(reference / path.name) != sha(path) for path in candidate.iterdir()
           if path.name not in different_binaries | {"SHA256SUMS", "plan.tsv"}):
        raise ValueError("Un module ou un tampon supplémentaire a changé")
    return ref["flot"]


def replace_kernel(out, lines, arch, label, origin, function, constants, grid):
    module = compile_kernel(out, arch, label, function, constants, grid)
    if module["fichier"] != origin["fichier"] or module["pointeurs_utiles"] != origin["pointeurs_utiles"]:
        raise ValueError(f"{label} : ABI du noyau incompatible")
    (index,) = (i for i, line in enumerate(lines) if line.startswith(f"kernel\t{label}\t"))
    lines[index] = "\t".join(map(str, ("kernel", label, module["fichier"], module["entree"],
                                         grid[0], module["threads"], module["partage"], *grid[1:])))


def assemble(reference, destination, d2_partition=False, fine=None):
    spec, _, _, operations = load_plan(reference)
    flow = spec["flot"]
    if (destination.exists() or spec["format_banc"] or flow not in (FLOW, LITE_FLOW)
            or not {"b4_warp_band", "b4_first_band"} <= spec["noyaux"].keys()):
        raise ValueError("Un plan mouvement par bandes et une nouvelle destination sont requis")
    if d2_partition and flow != LITE_FLOW:
        raise ValueError("L'option D2 partitionné vise l'entrée B2 du plan 4.22 Lite")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix="rife-residus-paires-") as directory:
        out = Path(directory) / "paquet"
        shutil.copytree(reference, out)
        plan = out / "plan.tsv"
        lines = plan.read_text().splitlines()
        function = rife_residual_pairs_fine if fine else rife_residual_pairs
        for label, constants, grid in targets(flow, fine):
            origin = spec["noyaux"][label]
            source_grid = ((grid[0] + 1) // 2, 1, 1) if label == "b4_residual" else grid
            source_symbol = "residual_c32" if label == "b4_residual" else "conv"
            if (origin["grille"] != source_grid or origin["pointeurs_utiles"] != 5 or origin["entree"] != source_symbol
                    or sum(name == label for name, _ in operations) != 8):
                raise ValueError(f"{label} : matériau de référence incompatible")
            replace_kernel(out, lines, spec["arch"], label, origin, function, constants, grid)
        if d2_partition:
            origin = spec["noyaux"]["b2_entry"]
            if origin["entree"] != "d2_entry" or origin["pointeurs_utiles"] != 7:
                raise ValueError("L'entrée B2 doit utiliser la colle D2 Lite d'origine")
            tile = 32
            grid = ((H * W // 4 + tile - 1) // tile, 3, 1)
            constants = dict(H=H, W=W, TILE=tile, LITE=True)
            replace_kernel(out, lines, spec["arch"], "b2_entry", origin, d2_entry_partitioned, constants, grid)
        plan.write_text("\n".join(lines) + "\n")
        checksum = out / "SHA256SUMS"
        names = [line.split("  ", 1)[1] for line in checksum.read_text().splitlines()]
        checksum.write_text("".join(f"{sha(out / file)}  {file}\n" for file in sorted(names)))
        check_comparable(reference, out, d2_partition, fine)
        out.rename(destination)
    residual_count = 8 * sum(1 for _ in targets(flow, fine))
    combined = " + D2 partition 32" if d2_partition else ""
    print(f"{spec['arch']} · {residual_count} résidus{combined} · {destination}", flush=True)


def output_quality(torch, buffers, frames, flow_name, flow, mask):
    frames_cpu = torch.from_numpy(frames)
    rgb = warped_rgb(torch, frames_cpu, buffers[flow_name].cpu(), buffers[MASK].cpu())
    rgb_ref = warped_rgb(torch, frames_cpu, flow.cpu(), mask.cpu())
    rgb_quality = quality(torch, rgb, rgb_ref)
    rms = rgb_quality["rms"]
    return {flow_name: quality(torch, buffers[flow_name], flow),
            MASK: quality(torch, buffers[MASK], mask),
            "rgb": rgb_quality, "psnr_rgb_db": -20 * math.log10(rms) if rms else float("inf")}


def compare(reference, candidate, fixtures, passes, d2_partition=False, fine=None):
    flow_name = check_comparable(reference, candidate, d2_partition, fine)
    _, _, _, plan = load_plan(reference)
    scopes = [("nouveau_b", 4, None), ("encodages_repris", 8, None)]
    if fine:
        for label, _, _ in targets(flow_name, fine):
            indices = [i for i, (name, _) in enumerate(plan) if name == label]
            first, last = indices[0] - 1, indices[-1] + 1
            if plan[first][0] != label.replace("_residual", "_second"):
                raise ValueError("La seconde convolution doit réinitialiser le résidu")
            scopes.append((label, first, last))
    with essai_exclusif():
        for fixture in fixtures:
            with (open_execution(reference, fixture) as (torch, baseline, run_ref, (frames, flow, mask)),
                  open_execution(candidate, fixture) as (_, trial, run_trial, _)):
                run_ref()
                run_trial()
                ort_flow, ort_mask = torch.from_numpy(flow).cuda(), torch.from_numpy(mask).cuda()
                checks = {
                    "direct_onnx": output_quality(torch, baseline, frames, flow_name, ort_flow, ort_mask),
                    "paires_onnx": output_quality(torch, trial, frames, flow_name, ort_flow, ort_mask),
                    "paires_direct": output_quality(torch, trial, frames, flow_name, baseline[flow_name], baseline[MASK]),
                }
                print(json.dumps({"fixture": str(fixture), "precision": checks}), flush=True)
                if any(max(row[flow_name]["rms"], row[MASK]["rms"]) > 0.015 or row["psnr_rgb_db"] < 50.0
                       for row in checks.values()):
                    raise RuntimeError("Flot, masque ou RGB hors tolérance")
                if not passes:
                    continue
                for scope, start, stop in scopes:
                    if stop is not None:
                        run_ref(0, start)
                        run_trial(0, start)
                    times = {"direct": [], "paires": []}
                    for variant in ("direct", "paires", "paires", "direct"):
                        run = run_ref if variant == "direct" else run_trial
                        times[variant].append(samples(torch, lambda: run(start, stop), passes))
                    print(json.dumps({"fixture": str(fixture), "perimetre": scope, "rejeu_abba_ms": times}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="job", required=True)
    build = commands.add_parser("assembler")
    build.add_argument("reference", type=Path)
    build.add_argument("destination", type=Path)
    build.add_argument("--d2-partition32", action="store_true", help="Combiner avec la colle B2 partitionnée de Lite")
    gpu = commands.add_parser("mesurer")
    gpu.add_argument("reference", type=Path)
    gpu.add_argument("candidat", type=Path)
    gpu.add_argument("fixtures", nargs="+", type=Path)
    gpu.add_argument("--passes", type=int, default=24)
    gpu.add_argument("--d2-partition32", action="store_true", help="Autoriser aussi la substitution de la colle B2 Lite")
    for command in (build, gpu):
        command.add_argument("--fins", nargs="?", const="deux", choices=("d2", "d1", "deux"),
                             help="Cibler D2 (C64), D1 (C32) ou les deux blocs fins")
    args = parser.parse_args()
    if args.job == "assembler":
        assemble(args.reference, args.destination, args.d2_partition32, args.fins)
    else:
        if args.passes < 0:
            parser.error("Nombre de passes invalide")
        compare(args.reference, args.candidat, args.fixtures, args.passes, args.d2_partition32, args.fins)


if __name__ == "__main__":
    main()
