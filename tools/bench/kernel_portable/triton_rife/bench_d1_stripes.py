"""Essaie un tampon HWC28 tournant qui tient dans le cache L2 de la RTX 4070 Ti."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

from bench import essai_exclusif, samples
from bench_chain import (D1_BAND_BYTES, D1_BAND_COUNT, D1_BAND_ROWS, D1_ORIGIN_BYTES, FLOW, H, MASK, W,
                         Package, compile_kernel, d1_band_launches, d1_band_origins, load_plan, open_execution, sha)
from bench_d1 import quality
from d1_packed import convolute_d1_stripe, prepare_d1_stripe


TILE = 32
SIZES = {"warp": ((D1_BAND_ROWS + 1) * W, prepare_d1_stripe),
         "conv": (D1_BAND_ROWS * W // 4, convolute_d1_stripe)}


def assemble(destination, arch):
    if destination.exists():
        raise ValueError("La variante attend une nouvelle destination")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix="rife-d1-bandes-") as root:
        out = Path(root) / "kernels"
        out.mkdir()
        kernels = {}
        for name, (count, function) in SIZES.items():
            grid = ((count + TILE - 1) // TILE, 1, 1)
            constants = dict(H=H, W=W, TILE=TILE, ROWS=D1_BAND_ROWS)
            kernels[name] = compile_kernel(out, arch, name, function, constants, grid)
        spec = {"arch": arch, "forme": [H, W], "poids": {}, "noyaux": kernels}
        (out / "plan.json").write_text(json.dumps(spec, indent=2) + "\n")
        out.rename(destination)
    print(f"{arch} · {D1_BAND_COUNT} bandes, tampon de {D1_BAND_BYTES} octets · {destination}", flush=True)


def package_for_player(reference, candidate, destination):
    spec, buffers, _, _ = load_plan(reference)
    if (destination.exists() or spec["format_banc"] or buffers.get("b4_entree") != H * W * 28 * 2
            or not {"b4_warp", "b4_first"} <= spec["noyaux"].keys()):
        raise ValueError("Un paquet lecteur HWC28 et une nouvelle destination sont requis")
    manifest = json.loads((candidate / "plan.json").read_text())
    if spec["arch"] != manifest["arch"] or spec["forme"] != manifest["forme"]:
        raise ValueError("L'architecture et la forme doivent correspondre au témoin")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix="rife-d1-lecteur-") as root:
        out = Path(root) / "paquet"
        omit = ["SHA256SUMS", "plan.tsv", *(spec["noyaux"][name]["fichier"] for name in ("b4_warp", "b4_first"))]
        shutil.copytree(reference, out, ignore=shutil.ignore_patterns(*omit))
        d1_band_origins().tofile(out / "d1_rows.bin")
        stages = {}
        for old, short in (("b4_warp", "warp"), ("b4_first", "conv")):
            name = old + "_band"
            kernel = manifest["noyaux"][short]
            binary = name + Path(kernel["fichier"]).suffix
            shutil.copyfile(candidate / kernel["fichier"], out / binary)
            x, y, z = kernel["grille"]
            stages[old] = ("kernel", name, binary, kernel["entree"], x, kernel["threads"], kernel["partage"], y, z)

        header, *lines = (reference / "plan.tsv").read_text().splitlines()
        records = [header.split("\t")]
        for line in lines:
            fields = line.split("\t")
            kind, name = fields[:2]
            if (kind, name) == ("buffer", "b4_entree"):
                records.append(("buffer", name, D1_BAND_BYTES, "-"))
                records.append(("buffer", "d1_rows", D1_BAND_COUNT * D1_ORIGIN_BYTES, "d1_rows.bin"))
                records.extend(("view", f"d1_row_{index}", "d1_rows", index * D1_ORIGIN_BYTES, D1_ORIGIN_BYTES)
                               for index in range(D1_BAND_COUNT))
            elif kind == "kernel" and name in stages:
                records.append(stages[name])
            elif kind == "launch" and name in stages:
                if name == "b4_warp":
                    records.extend(("launch", label, *args, "0", "0") for label, args in d1_band_launches())
            else:
                records.append(fields)
        (out / "plan.tsv").write_text("".join("\t".join(map(str, row)) + "\n" for row in records))
        checksums = out / "SHA256SUMS"
        checksums.write_text("".join(f"{sha(file)}  {file.name}\n" for file in sorted(out.iterdir())))
        load_plan(out)
        digest = sha(checksums)
        out.rename(destination)
    print(f"{spec['arch']} · manifeste {digest} · {destination}", flush=True)


def compare(reference, candidate, fixtures, passes):
    spec, _, _, ops = load_plan(reference)
    (warp_idx,) = (i for i, (name, _) in enumerate(ops) if name == "b4_warp")
    _, warp_args = ops[warp_idx]
    conv_name, conv_args = ops[warp_idx + 1]
    if (conv_name != "b4_first" or warp_args[-1] != conv_args[0]
            or len(warp_args) != 6 or len(conv_args) != 4):
        raise ValueError("Le témoin doit avoir les deux opérations D1 HWC28 consécutives")
    manifest = json.loads((candidate / "plan.json").read_text())
    if spec["arch"] != manifest["arch"] or spec["forme"] != manifest["forme"]:
        raise ValueError("L'architecture et la forme doivent correspondre au témoin")

    with essai_exclusif():
        for fixture in fixtures:
            with (open_execution(reference, fixture) as (torch, baseline, run_ref, _),
                  open_execution(reference, fixture) as (_, trial, run_trial, _)):
                package = Package(candidate, torch, manifest)
                try:
                    # Une adresse alignée par origine FP16, exactement représentable.
                    origins = torch.from_numpy(d1_band_origins()).cuda().unbind()
                    scratch = torch.full((D1_BAND_BYTES // 2,), float("nan"), device="cuda", dtype=torch.float16)
                    warp_inputs = tuple(trial[name] for name in warp_args[:-1])
                    weights, bias, output = (trial[name] for name in conv_args[1:])

                    def bands():
                        stream = torch.cuda.current_stream().cuda_stream
                        for origin in origins:
                            package.launch("warp", stream, *warp_inputs, origin, scratch)
                            package.launch("conv", stream, scratch, weights, bias, origin, output)

                    def graph(start):
                        run_trial(start, warp_idx)
                        bands()
                        run_trial(warp_idx + 2)

                    run_ref()
                    graph(0)
                    result = {name: quality(torch, trial[name], baseline[name])
                              for name in (conv_args[-1], FLOW, MASK)}
                    print(json.dumps({"fixture": str(fixture), "comparaison_fp16": result}), flush=True)
                    if any(values["diff_fp16"] for values in result.values()):
                        raise RuntimeError("Les bandes D1 doivent conserver tous les codes FP16")
                    if not passes:
                        continue

                    def reference_d1():
                        run_ref(warp_idx, warp_idx + 2)

                    def reference_graph():
                        run_ref(4)

                    def new_b():
                        graph(4)

                    for name, calls in (("d1", (reference_d1, bands)), ("graphe_nouveau_b", (reference_graph, new_b))):
                        times = {"HWC28": [], "bandes": []}
                        for index in (0, 1, 1, 0):
                            times[("HWC28", "bandes")[index]].append(samples(torch, calls[index], passes))
                        print(json.dumps({"perimetre": name, "rejeu_abba_ms": times}), flush=True)
                finally:
                    torch.cuda.synchronize()
                    package.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="job", required=True)
    build = commands.add_parser("assembler")
    build.add_argument("destination", type=Path)
    build.add_argument("--arch", choices=("sm89", "gfx1152"), required=True)
    player = commands.add_parser("lecteur")
    player.add_argument("reference", type=Path)
    player.add_argument("candidate", type=Path)
    player.add_argument("destination", type=Path)
    measure = commands.add_parser("mesurer")
    measure.add_argument("reference", type=Path)
    measure.add_argument("candidate", type=Path)
    measure.add_argument("fixtures", type=Path, nargs="+")
    measure.add_argument("--passes", type=int, default=24)
    args = cli.parse_args()
    if args.job == "assembler":
        assemble(args.destination, args.arch)
    elif args.job == "lecteur":
        package_for_player(args.reference, args.candidate, args.destination)
    else:
        if args.passes < 0:
            cli.error("Nombre de passes invalide")
        compare(args.reference, args.candidate, args.fixtures, args.passes)
