"""Tuner un sous-graphe statique FP16 linéaire ou HWC8, une entrée et une sortie.

Deux mires synthétiques, référence ORT CPU FP32, filtre L∞ du tuner, puis
validation indépendante et deux ABBA du plan original contre le plan retenu.
Lancer sous le verrou GPU ; ce banc ne qualifie pas la vidéo réelle.
"""

import argparse
import json
import math
from pathlib import Path
import re
import subprocess

import numpy as np

from justesse_cpu import reference
from qualify_trt import command, digest, write_json


def layout(tensor):
    fmt = tensor["ProfileInfo"][0]["Format"]
    if fmt == 'Non-vectorized channel-last FP16 format':
        return 'hwc'
    for marker, name in (("kLINEAR", "chw"), ("kHWC8", "hwc8"), ("kHWC", "hwc")):
        if re.search(rf"\b{marker}\b", fmt):
            return name
    raise RuntimeError(f"format de binding non pris en charge : {fmt}")


def bindings(report):
    tensors = json.loads(report.read_text())["I/O Tensors"]
    if len(tensors) != 2:
        raise RuntimeError("une entrée et une sortie seulement")
    for tensor in tensors:
        if tensor["DataType"] != "Half":
            raise RuntimeError("bindings FP16 requis")
        layout(tensor)
        if len(tensor["Dimensions"]) != 4 or not all(isinstance(d, int) and d > 0 for d in tensor["Dimensions"]):
            raise RuntimeError("formes statiques requises")
    return next(t for t in tensors if t["IOMode"] == "Input"), next(
        t for t in tensors if t["IOMode"] == "Output")


def pack(logical, fmt):
    if fmt == "chw":
        return np.ascontiguousarray(logical, dtype="<f2")
    if fmt == "hwc":
        return np.ascontiguousarray(logical.transpose(0, 2, 3, 1), dtype="<f2")
    if fmt != "hwc8":
        raise ValueError(fmt)
    n, c, h, w = logical.shape
    packed = np.zeros((n, h, w, (c + 7) // 8 * 8), dtype="<f2")
    packed[..., :c] = logical.transpose(0, 2, 3, 1)
    return packed


def unpack(raw, shape, fmt):
    if fmt == "chw":
        return raw.reshape(shape)
    if fmt == "hwc":
        n, c, h, w = shape
        return raw.reshape(n, h, w, c).transpose(0, 3, 1, 2)
    if fmt != "hwc8":
        raise ValueError(fmt)
    n, c, h, w = shape
    return raw.reshape(n, h, w, (c + 7) // 8 * 8)[..., :c].transpose(0, 3, 1, 2)


def inputs(shape):
    rng = np.random.default_rng(20261128)
    yield rng.uniform(-1, 1, size=shape).astype("<f2")
    n, c, h, w = shape
    y = np.linspace(-math.pi, math.pi, h, dtype=np.float32)[None, None, :, None]
    x = np.linspace(-math.pi, math.pi, w, dtype=np.float32)[None, None, None, :]
    channel = np.arange(c, dtype=np.float32)[None, :, None, None]
    batch = np.arange(n, dtype=np.float32)[:, None, None, None]
    yield (0.5 * np.sin(x * (channel % 3 + 1) + batch * .25) +
           0.5 * np.cos(y * (channel % 5 + 1) + channel * .2)).astype("<f2")


def case_inputs(shape, paths):
    if not paths:
        yield from inputs(shape)
        return
    yield next(inputs(shape))
    for path in paths:
        value = np.fromfile(path, dtype="<f2").reshape(shape)
        if not np.isfinite(value).all():
            raise ValueError(f"entrée non finie : {path}")
        yield value


def output_groups(channels, rife_roles, per_channel):
    if rife_roles:
        if channels != 52 or per_channel:
            raise ValueError('la séparation RIFE exige 52 canaux et un seul mode')
        return ((0, 16), (16, 20), (20, 52))
    return tuple((i, i + 1) for i in range(channels)) if per_channel else ()


def metrics(actual, oracle, groups=()):
    delta = actual.astype(np.float64) - oracle
    if not np.isfinite(delta).all():
        return {"nonfinite": int(np.count_nonzero(~np.isfinite(delta))), "min_psnr_db": -1.0}
    def db(ref, diff):
        peak = np.maximum(1, np.max(np.abs(ref), axis=tuple(range(1, ref.ndim))))
        mse = np.mean(diff * diff, axis=tuple(range(1, diff.ndim)))
        # Une sortie identique reçoit une borne finie, pour conserver un JSON standard.
        return 10 * np.log10(peak * peak / np.maximum(mse, 1e-30))

    psnr = db(oracle, delta)
    roles = {}
    if groups:
        role_db = np.stack([db(oracle[:, a:b], delta[:, a:b]) for a, b in groups])
        psnr = np.min(role_db, axis=0)
        roles = {"psnr_per_role_db": np.min(role_db, axis=1).tolist(),
                 "max_abs_per_role": [float(np.max(np.abs(delta[:, a:b]))) for a, b in groups],
                 "p99_abs_per_role": [float(np.quantile(np.abs(delta[:, a:b]), .99)) for a, b in groups]}
    return {"nonfinite": 0, "min_psnr_db": float(np.min(psnr)), **roles,
            "psnr_per_batch_db": psnr.tolist(), "max_abs": float(np.max(np.abs(delta))),
            "p99_abs": float(np.quantile(np.abs(delta), .99))}


def infer(args, plan, pair, output_shape, destination, inspector=None):
    destination.mkdir(parents=True)
    cmd = [args.trtexec, f"--loadEngine={plan}", f"--loadInputs={args.input_name}:{pair['input']}",
           "--warmUp=0", "--duration=0", "--iterations=1", "--dumpRawBindingsToFile"]
    if inspector:
        cmd.append(f"--exportLayerInfo={inspector}")
    command(cmd, destination, "infer")
    raw_in, = destination.glob("*.input.*.raw")
    raw_out, = destination.glob("*.output.*.raw")
    if digest(raw_in) != digest(pair["input"]):
        raise RuntimeError("entrée du moteur différente de la mire fixée")
    raw_in.unlink()  # copie temporaire vérifiée ; la mire canonique reste archivée
    return unpack(np.fromfile(raw_out, dtype="<f2"), output_shape, args.output_layout)


def baseline_pairs(args, input_shape, output_shape):
    pairs = []
    for index, value in enumerate(case_inputs(input_shape, args.input_nchw)):
        d = args.out / f"pair-{index}"
        d.mkdir()
        source, ref_half = d / "input.f16", d / "reference.f16"
        pack(value, args.input_layout).tofile(source)
        oracle = reference(args.model, value)
        if oracle.shape != tuple(output_shape) or not np.isfinite(oracle).all():
            raise RuntimeError("oracle FP32 invalide")
        oracle.astype("<f4").tofile(d / "oracle.f32")
        rounded = oracle.astype("<f2")
        pack(rounded, reference_layout(args)).tofile(ref_half)
        pair = {"input": source, "ref_half": ref_half, "oracle": oracle, "dir": d}
        actual = infer(args, args.baseline, pair, output_shape, d / "baseline")
        pair["baseline"] = metrics(actual, oracle, args.groups)
        if pair["baseline"]["nonfinite"] or pair["baseline"]["min_psnr_db"] < args.min_psnr:
            raise RuntimeError(f"plan original hors seuil : {pair['baseline']}")
        pair["rounded_max"] = float(np.max(np.abs(actual.astype(np.float32) - rounded.astype(np.float32))))
        write_json(d / "baseline.json", pair["baseline"])
        print("Mire", index, "référence originale", pair["baseline"], flush=True)
        pairs.append(pair)
    return pairs


def require_layout_filter_proof(binary, proof):
    qualification = json.loads(proof.read_text())
    cases = {row["case"]: row["actual_pass"] for row in qualification.get("results", {}).get("hwc8", [])}
    if qualification.get("trtexec_sha256") != digest(binary) or cases != {"exact": True, "last-pixel": False}:
        raise RuntimeError("comparateur HWC8 non qualifié pour ce binaire")


def reference_layout(args):
    return "chw" if getattr(args, "layout_aware_filter", None) else args.output_layout


def filter_flags(args, pairs):
    # TRT 11.3 traite le tampon HWC8 comme un préfixe plat de la taille logique : les
    # pixels finaux disparaissent et le padding fausse la comparaison. Garde externe obligatoire.
    if args.output_layout != "chw" and not getattr(args, "layout_aware_filter", None):
        return [f"--loadInputs={args.input_name}:{pairs[-1]['input']}"], {
            "internal_filter": False, "reason": "HWC8: taille logique et disposition physique incompatibles",
            "independent_min_psnr": args.min_psnr}
    # Seuil du filtre interne défini après mesure du témoin, avant toute construction candidate.
    maximum = max(p["rounded_max"] for p in pairs)
    threshold = maximum + max(.002, .1 * maximum)
    flags = ["--accuracyAlgorithm=lInf", f"--accuracyThreshold={threshold}"]
    for i, p in enumerate(pairs):
        flags.extend([f"--refPair={i}", f"--loadInputs={args.input_name}:{p['input']}",
                      f"--loadRefOutputs={args.output_name}:{p['ref_half']}"])
    return flags, {"internal_filter": True, "metric": "LInf FP16", "baseline_max": maximum,
                   "threshold": threshold, "independent_min_psnr": args.min_psnr,
                   "reference_layout": reference_layout(args)}


def search_flags(args):
    return [f"--builderOptimizationLevel={args.builder_level}", f"--tilingOptimizationLevel={args.tiling_level}",
            f"--tuningSearch={args.search}"]


def tune(args, pairs):
    cmd = [args.trtexec, f"--onnx={args.model}", *search_flags(args),
           "--profilingVerbosity=detailed", f"--tuneBuildRoutes={args.route}",
           f"--tuningTimeOut={args.tuning_timeout}", "--saveAllEngines",
           f"--saveEngine={args.out / 'tuned.plan'}", f"--tuningCacheFile={args.out / 'tuning.json'}",
           "--warmUp=500", "--duration=0", "--iterations=150"]
    if args.input_layout != "chw":
        cmd.append(f"--inputIOFormats={args.input_layout}")
    if args.output_layout != "chw":
        cmd.append(f"--outputIOFormats={args.output_layout}")
    flags, proof = filter_flags(args, pairs)
    cmd.extend(flags)
    write_json(args.out / "tuning-threshold.json", proof)
    command(cmd, args.out, "tuner", timeout=args.tuning_timeout + 180)


def candidate_eligible(got, base, min_psnr, groups=()):
    eligible = bool(not got["nonfinite"] and got["min_psnr_db"] >= min_psnr and
                    got["min_psnr_db"] >= base["min_psnr_db"] - .5 and
                    got["max_abs"] <= base["max_abs"] + max(.002, .1 * base["max_abs"]) and
                    got["p99_abs"] <= base["p99_abs"] + max(.0002, .1 * base["p99_abs"]))
    if eligible and groups:
        eligible = all(a >= b - .5 for a, b in zip(got["psnr_per_role_db"], base["psnr_per_role_db"])) and all(
            a <= b + max(floor, .1 * b)
            for name, floor in (("max_abs_per_role", .002), ("p99_abs_per_role", .0002))
            for a, b in zip(got[name], base[name]))
    return eligible


def validate_candidate(args, plan, label, pairs, output_shape, original_bindings, allow_output_layout=False):
    candidate_dir = args.out / "candidates" / label
    candidate_dir.mkdir(parents=True)
    eligible = True
    for i, p in enumerate(pairs):
        inspector = candidate_dir / "layers.json" if i == 0 else None
        actual = infer(args, plan, p, output_shape, candidate_dir / f"pair-{i}", inspector)
        got, base = metrics(actual, p["oracle"], args.groups), p["baseline"]
        # Pas de baisse significative de fidélité face au témoin en plus du seuil historique.
        got["eligible"] = candidate_eligible(got, base, args.min_psnr, args.groups)
        write_json(candidate_dir / f"pair-{i}.json", got)
        print(label, "mire", i, got, flush=True)
        eligible = eligible and got["eligible"]
    observed = bindings(candidate_dir / "layers.json")
    for i, (base, got) in enumerate(zip(original_bindings, observed)):
        expected_layout = args.output_layout if i == 1 and allow_output_layout else layout(base)
        if (base["Name"] != got["Name"] or base["Dimensions"] != got["Dimensions"] or
                expected_layout != layout(got)):
            raise RuntimeError("contrat des bindings modifié")
    return eligible


def saved_routes(path, records):
    return [r for r in records if "iter" in r and (p := path / f"tuned.plan.iter{r['iter']}").is_file()
            and p.stat().st_size > 0]


def prescreen(args, plan, pair, label):
    name = f"prescreen-{label}"
    samples = args.out / f"{name}.times.json"
    command([args.trtexec, f"--loadEngine={plan}", f"--loadInputs={args.input_name}:{pair['input']}",
             "--warmUp=500", "--duration=0", "--iterations=150", f"--exportTimes={samples}"], args.out, name)
    values = np.array([x["computeMs"] for x in json.loads(samples.read_text())])
    if len(values) < 150 or not np.all(np.isfinite(values) & (values > 0)):
        raise RuntimeError("présélection incomplète")
    return float(np.median(values))


def select_candidate(args, pairs, output_shape, original):
    # Le filtre global du tuner peut accepter un plan dont une seule mire se dégrade.
    # Parcourir les plans sauvegardés par présélection, à la recherche du premier admissible.
    records = [json.loads(line) for line in (args.out / "tuning.json").read_text().splitlines() if line.strip()]
    if args.recover_saved:
        # Le constructeur a pu écrire le plan avant l'échec du filtre interne. Comparer tous les plans
        # retrouvés à l'oracle, puis les chronométrer ; ne pas refaire des constructions déjà terminées.
        routes = saved_routes(args.out, records)
    else:
        routes = sorted((r for r in records if "iter" in r and not r.get("crash") and r.get("gpu_time", 0) > 0),
                        key=lambda r: r["gpu_time"])
    outcomes = []
    for r in routes:
        label = f"route-{r['iter']:02d}"
        plan = args.out / f"tuned.plan.iter{r['iter']}"
        try:
            eligible = validate_candidate(args, plan, label, pairs, output_shape, original)
            outcome = {"label": label, "route": r["build_route"], "eligible": eligible,
                       "plan": str(plan), "sha256": digest(plan)}
            if args.recover_saved:
                outcome["recovered"] = True
                if eligible:
                    outcome["prescreen_ms"] = prescreen(args, plan, pairs[-1], label)
            else:
                outcome["prescreen_ms"] = r["gpu_time"]
        except (subprocess.SubprocessError, OSError, ValueError, RuntimeError) as exc:
            outcome = {"label": label, "eligible": False, "error": str(exc)}
        outcomes.append(outcome)
        write_json(args.out / "candidate-validation.json", outcomes)
        if outcome["eligible"] and not args.recover_saved:
            write_json(args.out / "selected.json", outcome)
            return plan
    admissible = [r for r in outcomes if r["eligible"]]
    if admissible:
        best = min(admissible, key=lambda r: r["prescreen_ms"])
        write_json(args.out / "selected.json", best)
        return Path(best["plan"])
    write_json(args.out / "selected.json", None)
    raise RuntimeError("aucune route admissible ; aucun chrono de qualification")


def abba(args, pair, selected):
    results = []
    for i, kind in enumerate(["baseline", "tuned", "tuned", "baseline"] * 2, 1):
        plan = args.baseline if kind == "baseline" else selected
        label = f"abba-{i:02d}-{kind}"
        samples = args.out / f"{label}.times.json"
        command([args.trtexec, f"--loadEngine={plan}", f"--loadInputs={args.input_name}:{pair['input']}",
                 "--warmUp=1000", "--duration=0", f"--iterations={args.iterations}", "--percentile=50,95,99",
                 f"--exportTimes={samples}"], args.out, label)
        values = np.array([x["computeMs"] for x in json.loads(samples.read_text())])
        if len(values) < args.iterations or not np.all(np.isfinite(values) & (values > 0)):
            raise RuntimeError("chrono incomplet")
        p50, p95, p99 = np.quantile(values, [.5, .95, .99])
        row = {"pass": label, "candidate": kind, "count": int(len(values)), "p50_ms": float(p50),
               "p95_ms": float(p95), "p99_ms": float(p99)}
        results.append(row)
        write_json(args.out / "abba.json", results)
        print(row, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("trtexec", "model", "baseline", "inspector", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--route", required=True)
    parser.add_argument("--builder-level", type=int, choices=range(6), default=3)
    parser.add_argument("--tiling-level", type=int, choices=range(4), default=0)
    parser.add_argument("--search", choices=("fast", "mixed", "full"), default="fast")
    parser.add_argument("--min-psnr", type=float, default=45)
    parser.add_argument("--tuning-timeout", type=int, default=360)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--input-nchw", type=Path, action="append", default=[],
                        help="entrée réelle FP16 logique, répétable ; ajoute une mire uniforme")
    roles = parser.add_mutually_exclusive_group()
    roles.add_argument("--rife-roles", action="store_true", help="flot 16, masque 4, traits 32")
    roles.add_argument("--per-channel", action="store_true", help="protéger chaque canal de sortie")
    parser.add_argument("--layout-aware-filter", type=Path,
                        help="preuve du comparateur corrigé, test matériel avec SHA du trtexec")
    parser.add_argument("--resume", action="store_true", help="réutiliser les mires et routes déjà construites")
    parser.add_argument("--recover-saved", action="store_true", help="valider et présélectionner des plans écrits avant un échec")
    args = parser.parse_args()
    if min(args.tuning_timeout, args.iterations) <= 0:
        parser.error("délais et itérations positifs attendus")
    if args.recover_saved and not args.resume:
        parser.error("--recover-saved exige --resume")
    for k in ("trtexec", "model", "baseline", "inspector", "out"):
        setattr(args, k, getattr(args, k).resolve())
    args.input_nchw = [p.resolve() for p in args.input_nchw]
    if args.layout_aware_filter:
        args.layout_aware_filter = args.layout_aware_filter.resolve()
        require_layout_filter_proof(args.trtexec, args.layout_aware_filter)
    args.out.mkdir(parents=True, exist_ok=args.resume)
    original = bindings(args.inspector)
    args.input_name, args.output_name = (t["Name"] for t in original)
    in_shape, out_shape = (t["Dimensions"] for t in original)
    args.input_layout, args.output_layout = (layout(t) for t in original)
    if args.layout_aware_filter and args.output_layout == 'hwc':
        parser.error('comparateur interne HWC non qualifié')
    try:
        args.groups = output_groups(out_shape[1], args.rife_roles, args.per_channel)
    except ValueError as error:
        parser.error(str(error))
    identity_paths = [args.trtexec, args.model, args.baseline, args.inspector, *args.input_nchw]
    if args.layout_aware_filter:
        identity_paths.append(args.layout_aware_filter)
    hashes = {str(p): digest(p) for p in identity_paths}
    experiment = {"route": args.route, "search_flags": search_flags(args), "min_psnr": args.min_psnr,
                  "rife_roles": args.rife_roles, "input_layout": args.input_layout, "output_layout": args.output_layout,
                  "layout_aware_filter": bool(args.layout_aware_filter)}
    if args.per_channel:
        experiment['per_channel'] = True
    if args.resume:
        if json.loads((args.out / "sha256.json").read_text()) != hashes or (args.out / "abba.json").exists():
            raise RuntimeError("identité différente ou ABBA déjà commencé")
        if (args.out / "search.json").exists() and json.loads((args.out / "search.json").read_text()) != experiment:
            raise RuntimeError("configuration de recherche différente")
    else:
        write_json(args.out / "sha256.json", hashes)
        write_json(args.out / "search.json", experiment)
    command(["nvidia-smi", "-q"], args.out, "gpu-resume-before" if args.resume else "gpu-before")
    with (args.out / ("gpu-resume.csv" if args.resume else "gpu.csv")).open("w") as stream:
        sampler = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,temperature.gpu,clocks.sm,clocks.mem,power.draw,memory.used,utilization.gpu",
                                    "--format=csv", "-lms", "250"], stdout=stream, stderr=subprocess.STDOUT)
        try:
            if args.resume:
                pairs = []
                for i in range(1 + len(args.input_nchw) if args.input_nchw else 2):
                    d = args.out / f"pair-{i}"
                    pairs.append({"input": d / "input.f16", "ref_half": d / "reference.f16", "dir": d,
                                  "oracle": np.fromfile(d / "oracle.f32", dtype="<f4").reshape(out_shape).astype(np.float64),
                                  "baseline": json.loads((d / "baseline.json").read_text())})
            else:
                pairs = baseline_pairs(args, in_shape, out_shape)
                tune(args, pairs)
            selected = select_candidate(args, pairs, out_shape, original)
            abba(args, pairs[-1] if args.input_nchw else pairs[0], selected)
        finally:
            sampler.terminate()
            sampler.wait(timeout=10)
            command(["nvidia-smi", "-q"], args.out, "gpu-resume-after" if args.resume else "gpu-after")


if __name__ == "__main__":
    main()
