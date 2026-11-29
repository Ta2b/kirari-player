"""Compare la matérialisation HWC28 au warp intégré à la convolution RIFE D1."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

from bench import essai_exclusif, samples
from bench_chain import (FLOW, H, HEADER, MASK, PACKED_HEADER, W, compile_kernel, load_plan,
                         open_execution, sha)
from bench_d1 import quality
from d1_packed import convolute_d1_input, prepare_d1_input


def build(reference, destination):
    import triton

    plan, *_ = load_plan(reference)
    original = (reference / "plan.tsv").read_text().splitlines()
    format_name, w, h, model = original[0].split("\t")
    if format_name != HEADER or destination.exists():
        raise ValueError("Un nouveau dossier et le plan de référence standard sont requis")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix="rife-d1-hwc28-") as root:
        out = Path(root) / "paquet"
        out.mkdir()
        omit = {"plan.tsv", "SHA256SUMS", plan["noyaux"]["b4_first"]["fichier"]}
        for file in reference.iterdir():
            if file.name not in omit:
                shutil.copyfile(file, out / file.name)

        compiled_rows = []
        packed = "b4_entree"
        for name, function, tile, count in (
                ("b4_warp", prepare_d1_input, 32, H * W),
                ("b4_first", convolute_d1_input, 32, H * W // 4)):
            grid = (triton.cdiv(count, tile), 1, 1)
            meta = compile_kernel(out, plan["arch"], name, function, dict(H=H, W=W, TILE=tile), grid)
            compiled_rows.append(("kernel", name, meta["fichier"], meta["entree"], grid[0],
                                  meta["threads"], meta["partage"], grid[1], grid[2]))

        records = [(PACKED_HEADER, w, h, model), ("buffer", packed, 2 * H * W * 28, "-")]
        for line in original[1:]:
            fields = tuple(line.split("\t"))
            if fields[:2] == ("kernel", "b4_first"):
                records.extend(compiled_rows)
            elif fields[:2] == ("launch", "b4_first"):
                image, enc_a, enc_b, y3, weights, bias, flow, output, null_a, null_b = fields[2:]
                records.append(("launch", "b4_warp", image, enc_a, enc_b, y3, flow, packed, null_a, null_b))
                records.append(("launch", "b4_first", packed, weights, bias, output, null_a, null_b))
            else:
                records.append(fields)
        (out / "plan.tsv").write_text("".join("\t".join(map(str, row)) + "\n" for row in records))
        (out / "SHA256SUMS").write_text("".join(f"{sha(file)}  {file.name}\n" for file in sorted(out.iterdir())))
        load_plan(out)
        out.rename(destination)
    print(f"{plan['arch']} · 30 noyaux · 69 lancements · {destination}", flush=True)


def compare(reference, candidate, fixtures, passes):
    ref, _, _, ref_ops = load_plan(reference)
    got, _, _, got_ops = load_plan(candidate)
    if ref["modele_sha256"] != got["modele_sha256"] or ref["arch"] != got["arch"]:
        raise ValueError("Les variantes doivent utiliser le même modèle sur la même architecture")
    ref_first = next(i for i, (label, _) in enumerate(ref_ops) if label == "b4_first")
    got_first = next(i for i, (label, _) in enumerate(got_ops) if label == "b4_warp")
    with essai_exclusif():
        for fixture in fixtures:
            with (open_execution(reference, fixture) as (torch, baseline, run_ref, _),
                  open_execution(candidate, fixture) as (_, trial, run_trial, _)):
                run_ref()
                run_trial()
                checks = {k: quality(torch, trial[k], baseline[k]) for k in ("first", FLOW, MASK)}
                print(json.dumps({"fixture": str(fixture), "comparaison_fp16": checks}), flush=True)
                if (checks["first"]["rms"] > 0.00001 or checks["first"]["max"] > 0.001
                        or any(checks[name]["rms"] > 0.001 for name in (FLOW, MASK))):
                    raise RuntimeError("La variante dépasse la tolérance à la sortie du noyau ou du graphe")
                if not passes:
                    continue
                scopes = {"d1": (lambda: run_ref(ref_first, ref_first + 1),
                                 lambda: run_trial(got_first, got_first + 2)),
                          "graphe_nouveau_b": (lambda: run_ref(4), lambda: run_trial(4))}
                for label, calls in scopes.items():
                    times = {"fusionne": [], "materialise": []}
                    for index in (0, 1, 1, 0):
                        times[("fusionne", "materialise")[index]].append(samples(torch, calls[index], passes))
                    print(json.dumps({"perimetre": label, "rejeu_abba_ms": times}), flush=True)


def promote(candidate, destination):
    plan, *_ = load_plan(candidate)
    if not plan["format_banc"] or destination.exists():
        raise ValueError("Un paquet de banc HWC28 et une nouvelle destination sont requis")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix="rife-lecteur-") as root:
        out = Path(root) / "paquet"
        shutil.copytree(candidate, out)
        path = out / "plan.tsv"
        _, rest = path.read_bytes().split(b"\t", 1)
        path.write_bytes(HEADER.encode() + b"\t" + rest)
        checksum = out / "SHA256SUMS"
        lines = [line for line in checksum.read_text().splitlines() if not line.endswith("  plan.tsv")]
        checksum.write_text("\n".join(sorted([*lines, f"{sha(path)}  plan.tsv"], key=lambda s: s.split("  ")[1])) + "\n")
        load_plan(out)
        out.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="job", required=True)
    pack = commands.add_parser("assembler")
    pack.add_argument("reference", type=Path)
    pack.add_argument("destination", type=Path)
    release = commands.add_parser("lecteur")
    release.add_argument("candidat", type=Path)
    release.add_argument("destination", type=Path)
    measure = commands.add_parser("mesurer")
    measure.add_argument("reference", type=Path)
    measure.add_argument("candidat", type=Path)
    measure.add_argument("fixtures", type=Path, nargs="+")
    measure.add_argument("--passes", type=int, default=20)
    args = parser.parse_args()
    if args.job == "assembler":
        build(args.reference, args.destination)
    elif args.job == "lecteur":
        promote(args.candidat, args.destination)
    else:
        if args.passes < 0:
            parser.error("Nombre de passes invalide")
        compare(args.reference, args.candidat, args.fixtures, args.passes)
