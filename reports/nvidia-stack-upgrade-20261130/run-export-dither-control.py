#!/usr/bin/env python3
"""Relit les deux piles à cache fermé : même RGB, contrôle sans tramage hors produit."""

import argparse
import fcntl
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


REPORT = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


base = load("export_probe", REPORT / "run-export-dither-probe.py")
PTS = (501000, 605000, 730000)
PLANES = ("Y", "U", "V")
B3 = base.BASE / "export-b3-f16-probe"
B4 = base.BASE / "export-b4-separate-probe"
VERDICT = ".cache/kirari/engines/rife-natif-349a53a65dbc386e.verdict"
VERDICT_SHA = "3b30ab07b72fec0947fa0ab7e507ada13252982409a5689592cb6bafc516fd93"


def result(log):
    hashes, args, points, seen = {}, {}, {}, {}
    for line in log.splitlines():
        if line.startswith("EXPORT-PROBE hash "):
            _, _, label, count, digest = line.split()
            base.require(label not in hashes and re.fullmatch(r"[0-9a-f]{64}", digest), "SHA dupliqué ou invalide")
            hashes[label] = {"codes": int(count), "sha256": digest}
        elif line.startswith("DITHER-CONTROL "):
            _, kind, *fields = line.split()
            if kind == "result":
                pts, source, status = fields
                pts = int(pts)
                base.require(pts not in seen and status == "ok", f"Sonde incomplète à {pts}")
                seen[pts] = source
            elif kind in ("args", "point"):
                table = args if kind == "args" else points
                record = dict(field.split("=", 1) for field in fields)
                pts = int(record.pop("pts"))
                base.require(pts not in table, f"Mesure {kind} dupliquée à {pts}")
                table[pts] = record
    base.require(seen == {501000: "source=1", 605000: "source=0", 730000: "source=0"}
                 and set(args) == set(PTS), "Sources ou PTS incomplets")
    base.require({p: (int(v["x"]), int(v["y"])) for p, v in points.items()} == {605000: (1987, 922), 730000: (1562, 975)},
                 "Points de synthèse manquants")
    for pts in PTS:
        before, after = (hashes[f"{pts}-rgb-{s}"] for s in ("before", "after"))
        base.require(before == after and before["codes"] == 33177600, f"Texture RGB changée à {pts}")
        for plane, count in zip(PLANES, (8294400, 2073600, 2073600), strict=True):
            for mode in ("prod", "disabled"):
                base.require(hashes[f"{pts}-{mode}-{plane}"]["codes"] == count, f"Plan {plane} incomplet")
    return {"hashes": hashes, "conversion_args": args, "synthetic_points": points}


def run(stack, all_trt, b3_f16, b4_separate, transient_video=None, ram_retry=False):
    old = stack == "11.3"
    backend_probe = b3_f16 or b4_separate
    base.require(sum((all_trt, b3_f16, b4_separate)) <= 1, "Choisir une seule ablation")
    base.require(not backend_probe or not old, "Variantes B3/B4 : seulement en hybride 11.5")
    control = base.BASE / ("export-dither-control-113-reference" if old else "export-dither-control")
    if b3_f16:
        control = B3
    if b4_separate:
        control = B4
    previous = base.BASE / "export-dither-isolation-113-reference" if old else base.PROBE
    profile = control if backend_probe else previous if old else base.BASE / "combined-11.5"
    prior = json.loads((previous / "run/result.json").read_text())
    c = load("combined", REPORT / "run-combined-11.5.py")
    e = load("export_tools", base.ROOT / "build/chantier-nvidia/qualifier-export-combine.py")
    if old:
        legacy = load("stage113", REPORT.parent / "nvidia-builder-direct-implementation-20261129/cloud-exact/stage.py")
        def verify():
            legacy.verify_stage(base.REF113)
    else:
        verify = c.verify_stage
    stage = control / "stage"
    subprocess.run(["sha256sum", "--strict", "-c", str(control / "build.sha256")], check=True)
    probe_paths = [base.BASE / "combined-11.5/profil" / VERDICT, profile / "profil" / VERDICT]
    command = json.loads((previous / "run/command.json").read_text())
    argv = command["argv"]
    base.require(c.sha(Path(argv[2])) == command["source_sha256"], "Source modifiée")
    base.require(shutil.disk_usage(control).free >= 3 * 1024**3, "Réserve disque insuffisante")
    with open("/run/user/1000/kirari-banc-zml-1000.lock", "rb") as one, (
            base.ROOT / "build/chantier-nvidia/rtx.lock").open("rb") as two:
        for lk in (one, two):
            fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
        c.guard()
        verify()
        if backend_probe:
            base.require(all(c.sha(path) == VERDICT_SHA for path in probe_paths), "Verdict RIFE différent")
        cache = c.plans(profile / "profil")
        expected_cache = prior["cache_after"] if old else command["cache_before"]
        base.require(cache and cache == expected_cache, "Cache différent de la preuve précédente")
        out = control / ("run-ram" if ram_retry else "run-rife-trt" if all_trt else "run")
        out.mkdir()
        settings, output = out / "settings", (transient_video or out) / "combined.mkv"
        e.combine.configure(settings, "cuda-natif", grade=False)
        with (settings / "play.toml").open("a") as stream:
            stream.write('\n[updates]\nmode = "never"\n')
        paths = {"--data-dir=": settings, "--stats=": out / "reader.tsv", "--bench-out=": out / "reader.toml",
                 "--keys=0.5:export-lossless=": output}
        argv[0] = str(stage / "kirari")
        for prefix, path in paths.items():
            idx = [i for i, value in enumerate(argv) if value.startswith(prefix)]
            base.require(len(idx) == 1, f"Argument absent ou ambigu : {prefix}")
            argv[idx[0]] = f"{prefix}{path}"
        if "--trt-cache-only" not in argv:
            argv.append("--trt-cache-only")
        if all_trt:
            argv.append("--no-rife-native")
        env = e.player_environment(profile)
        env.pop("LD_PRELOAD", None)
        env.update(LD_LIBRARY_PATH=str(stage), SDL_VIDEODRIVER="wayland", KIRARI_AB_RIFE_D1_CRD="0")
        if backend_probe:
            env.update(LD_DEBUG="libs", LD_DEBUG_OUTPUT=str(out / "loader"))
        (out / "command.json").write_text(json.dumps({**command, "argv": argv, "cache_before": cache}, indent=2) + "\n")
        with (out / "reader.log").open("w") as stream:
            process = subprocess.run(argv, env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=180)
        (out / "reader.exit").write_text(f"{process.returncode}\n")
        base.require(process.returncode == 0 and output.is_file(), "Lecteur ou export en échec")
        c.guard()
        verify()
        base.require(c.plans(profile / "profil") == cache, "Plans changés")
        if backend_probe:
            base.require(all(c.sha(path) == VERDICT_SHA for path in probe_paths), "Verdict RIFE modifié")
            subprocess.run(["sha256sum", "--strict", "-c", str(control / "build.sha256")], check=True)
    log = (out / "reader.log").read_text(errors="replace")
    version = "110300" if old else "110500"
    base.require(f"TensorRT {version} sur NVIDIA GeForce RTX 4070 Ti" in log and "export terminé : 47 images" in log,
                 "Version ou export inattendu")
    base.require(not re.search(r"DeviceLost|lecture sans elle|RIFE à la place|Vulkan à la place|construction de aji-v3-", log, re.I),
                 "Erreur GPU, repli ou construction en mode cache fermé")
    native = re.search(r"RIFE natif (?:retenu|repris du verdict gardé)", log)
    base.require(bool(native) != all_trt and "RIFE fusionné chargé" in log, "Route RIFE différente de la demande")
    evidence = result(log)
    if backend_probe:
        checker = load("b3_verify", REPORT / "verify-rife-b3-probe.py")
        evidence["b4_route_replays" if b4_separate else "b3_route_replays"] = checker.verify_route(log, b4_separate)
        loader_evidence = [line.strip() for path in out.glob("loader.*")
                           for line in path.read_text(errors="replace").splitlines()
                           if "calling init:" in line and line.endswith("/kirari_backend_tensorrt.so")]
        expected = f"calling init: {stage / 'kirari_backend_tensorrt.so'}"
        base.require(loader_evidence and all(expected in line for line in loader_evidence), "Module diag non chargé")
        evidence["loader_init"] = loader_evidence
        evidence["verdict_unchanged"] = True
    sampled = {f"prod-{key}": evidence["hashes"][f"501000-prod-{key}"] for key in PLANES}
    base.check_ffv1(output, previous / "run/combined.mkv", sampled)
    if transient_video:
        evidence["transient_export_sha256"] = c.sha(output)
    evidence["f25_same_rgb_as_previous"] = evidence["hashes"]["501000-rgb-before"] == prior["hashes"]["rgb-before"]
    evidence["f25_same_prod_as_previous"] = all(sampled[k] == prior["hashes"][k] for k in sampled)
    evidence["all_rife_blocks_trt"] = all_trt
    evidence["b3_f16_probe"] = b3_f16
    evidence["b4_separate_end_probe"] = b4_separate
    (out / "result.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(stack, "trois sondes, plans inchangés, F25 confirmé dans FFV1", flush=True)


def compare(all_trt, b3_f16, b4_separate, ram_retry=False):
    base.require(sum((all_trt, b3_f16, b4_separate)) <= 1, "Choisir une seule ablation")
    run_dir = "run-rife-trt" if all_trt else "run"
    if b3_f16:
        paths = (base.BASE / "export-dither-control/run/result.json", B3 / "run/result.json")
        delta_label = "b3_f16_minus_mixed"
    elif b4_separate:
        b4_run = "run-ram" if ram_retry else "run"
        paths = (base.BASE / "export-dither-control/run/result.json", B4 / b4_run / "result.json")
        delta_label = "b4_separate_minus_fused"
    else:
        paths = tuple(base.BASE / f"export-dither-control{tag}/{run_dir}/result.json" for tag in ("-113-reference", ""))
        delta_label = "115_minus_113"
    a, b = (json.loads(path.read_text()) for path in paths)
    rows = {}
    for pts in PTS:
        row = {"rgb_equal": a["hashes"][f"{pts}-rgb-before"] == b["hashes"][f"{pts}-rgb-before"],
               "public_args_equal": a["conversion_args"][str(pts)] == b["conversion_args"][str(pts)]}
        for key in ("prod", "disabled"):
            row[f"{key}_YUV_equal"] = {p: a["hashes"][f"{pts}-{key}-{p}"] == b["hashes"][f"{pts}-{key}-{p}"] for p in PLANES}
        if pts != 501000:
            row["point"] = {f"{delta_label}_{key}": int(b["synthetic_points"][str(pts)][key]) - int(a["synthetic_points"][str(pts)][key])
                            for key in ("prod", "disabled")}
        rows[pts] = row
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--stack", choices=("11.3", "11.5"))
    group.add_argument("--compare", action="store_true")
    cli.add_argument("--rife-trt", action="store_true", help="ablation des noyaux RIFE natifs seulement")
    cli.add_argument("--b3-f16", action="store_true", help="stage privé avec B3 f16 seulement")
    cli.add_argument("--b4-separate-end", action="store_true", help="stage privé avec la fin B4 séparée")
    cli.add_argument("--ram-export", action="store_true", help="dossier vidéo éphémère sur /dev/shm pour B4")
    cli.add_argument("--local-authorized", action="store_true")
    opts = cli.parse_args()
    base.require(not opts.ram_export or opts.b4_separate_end, "Le dossier RAM est réservé à l'essai B4")
    if opts.compare:
        compare(opts.rife_trt, opts.b3_f16, opts.b4_separate_end, opts.ram_export)
    else:
        base.require(opts.local_authorized, "Exécution GPU locale non autorisée")
        if opts.b4_separate_end:
            disk = "/dev/shm" if opts.ram_export else "/tmp"
            base.require(shutil.disk_usage(disk).free >= 640 * 1024**2, "Réserve vidéo temporaire insuffisante")
            with tempfile.TemporaryDirectory(dir=disk, prefix="kirari-b4-export-") as video:
                run(opts.stack, opts.rife_trt, opts.b3_f16, True, Path(video), opts.ram_export)
        else:
            run(opts.stack, opts.rife_trt, opts.b3_f16, False)
