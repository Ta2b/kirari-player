#!/usr/bin/env python3
"""Une source à 501 ms, un slot RGB, deux renderers neufs, aucune promotion."""

import argparse
import fcntl
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import shutil
import subprocess


REPORT = Path(__file__).resolve().parent
ROOT = REPORT.parents[1]
BASE = ROOT / "build/chantier-nvidia/upgrade-11.5-20261130"
PROBE = BASE / "export-dither-isolation"
PREVIOUS = BASE / "export-combined-11.5"
REF113 = ROOT / "build/chantier-nvidia/qualification-cloud-module-2dd6daf-20261130"
NAMES = ("Y", "U", "V")


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def probe_evidence(log):
    require(log.count("EXPORT-PROBE result ok") == 1 and "EXPORT-PROBE result failure" not in log,
            "Une unique sonde complète était attendue")
    require(len(re.findall(r"EXPORT-PROBE input pts=501000 slot=\d+ generation=\d+ ready=\d+ source=1", log)) == 1,
            "PTS ou provenance source inattendus")
    hashes, differences, phases = {}, {}, {}
    for line in log.splitlines():
        if not line.startswith("EXPORT-PROBE "):
            continue
        _, kind, *fields = line.split()
        if kind == "hash":
            label, count, digest = fields
            require(label not in hashes and re.fullmatch(r"[0-9a-f]{64}", digest), "SHA manquant ou dupliqué")
            hashes[label] = {"codes": int(count), "sha256": digest}
        elif kind == "diff":
            label, plane, count, changed, over, peak, total, sq = fields
            count, changed, over, peak, total, sq = map(int, (count, changed, over, peak, total, sq))
            plane = NAMES[int(plane)]
            require(plane not in differences.setdefault(label, {}), "Mesure de plan dupliquée")
            differences[label][plane] = {"codes": count, "changed": changed, "over_one": over, "max_abs": peak,
                                         "mean": total / count, "squared_error": sq,
                                         "psnr_db": 10 * math.log10(1023**2 * count / sq) if sq else None}
        elif kind == "phase64":
            require(fields[0] not in phases, "Mesure de motif dupliquée")
            phases[fields[0]] = float(fields[1])
    expected_groups = {"a0-a1", "b0-b1", "a0-b0", "prod-a0"}
    expected_hashes = {"rgb-before", "rgb-after"} | {f"{a}-{b}" for a in ("prod", "a0", "a1", "b0", "b1") for b in NAMES}
    require(set(differences) == set(phases) == expected_groups and set(hashes) == expected_hashes,
            "Preuves de plans incomplètes")
    require(hashes["rgb-before"] == hashes["rgb-after"] and hashes["rgb-before"]["codes"] == 3840 * 2160 * 4,
            "L'empreinte RGB échantillonné a changé")
    for name, count in zip(NAMES, (3840 * 2160, 1920 * 1080, 1920 * 1080), strict=True):
        require(all(group[name]["codes"] == count for group in differences.values()), "Plan incomplet")
        require(all(hashes[f"{tag}-{name}"]["codes"] == count for tag in ("prod", "a0", "a1", "b0", "b1")),
                "Taille de plan inattendue")
    repeated = all(metrics["changed"] == 0 for key in ("a0-a1", "b0-b1") for metrics in differences[key].values())
    y = differences["a0-b0"]["Y"]
    same = all(metrics["changed"] == 0 for metrics in differences["a0-b0"].values())
    blue_noise_signature = (0.25 <= y["changed"] / y["codes"] <= 0.40 and 0.34 <= phases["a0-b0"] <= 0.46
                            and max(p["max_abs"] for p in differences["a0-b0"].values()) == 1)
    return {"hashes": hashes, "differences": differences, "phase64_sigma_luma": phases,
            "repeated_bit_exact": repeated, "new_renderers_bit_exact": same,
            "reproduces_inter_instance_dither_signature": repeated and blue_noise_signature}


def check_ffv1(output, original, hashes):
    def video_meta(path):
        return json.loads(subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
            "stream=codec_name,width,height,pix_fmt,time_base,color_range,color_space,color_transfer,color_primaries:frame=pts",
            "-of", "json", str(path)], timeout=90))
    meta = video_meta(output)
    require(meta == video_meta(original), "Format, couleurs ou liste des PTS différents de l'export précédent")
    require(len(meta["frames"]) == 47 and meta["frames"][24]["pts"] == 501, "F25 n'est pas la source à 501 ms")
    stream = meta["streams"][0]
    require((stream["codec_name"], stream["pix_fmt"], stream["width"], stream["height"]) ==
            ("ffv1", "yuv420p10le", 3840, 2160), "FFV1 4K 10 bits attendu")
    raw = subprocess.check_output(["ffmpeg", "-nostdin", "-v", "error", "-hwaccel", "none", "-threads", "2",
                                   "-i", str(output), "-vf", r"select=eq(n\,24)", "-frames:v", "1", "-pix_fmt",
                                   "yuv420p10le", "-c:v", "rawvideo", "-threads", "1", "-f", "rawvideo", "-"], timeout=90)
    offset, view = 0, memoryview(raw)
    for name in NAMES:
        expected = hashes[f"prod-{name}"]
        end = offset + 2 * expected["codes"]
        require(end <= len(view) and hashlib.sha256(view[offset:end]).hexdigest() == expected["sha256"],
                f"Le plan {name} réel avant FFV1 et le F25 décodé diffèrent")
        offset = end
    require(offset == len(raw), "Taille de F25 inattendue")
    return stream


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-authorized", action="store_true", required=True)
    parser.add_argument("--stack", choices=("11.3", "11.5"), default="11.5")
    args = parser.parse_args()
    old = args.stack == "11.3"
    probe = BASE / "export-dither-isolation-113-reference" if old else PROBE
    c = load("combined", REPORT / "run-combined-11.5.py")
    e = load("export_tools", ROOT / "build/chantier-nvidia/qualifier-export-combine.py")
    profile = probe if old else BASE / "combined-11.5"
    verify_reference = None
    if old:
        require((PROBE / "run/result.json").is_file(), "Résultat 11.5 initial manquant")
        stage_module = load("stage113", REPORT.parent / "nvidia-builder-direct-implementation-20261129/cloud-exact/stage.py")
        def verify_reference():
            stage_module.verify_stage(REF113)
        for name in (f"onnx/{c.SPAN}", f"rife/{c.RIFE}", "temporalfix/temporalfix_s1_v1.1_op18_fp16.onnx"):
            require(c.sha(REF113 / "stage/models" / name) == c.sha(c.STAGE / "models" / name), f"Poids différent : {name}")
    command = json.loads((PREVIOUS / "command.json").read_text())
    argv = command["argv"]
    require(c.sha(Path(argv[2])) == command["source_sha256"], "Source différente")
    require(shutil.disk_usage(probe).free >= 3 * 1024**3, "Réserve disque insuffisante")
    subprocess.run(["sha256sum", "--strict", "-c", str(probe / "build.sha256")], check=True)
    with open("/run/user/1000/kirari-banc-zml-1000.lock", "rb") as one, (ROOT / "build/chantier-nvidia/rtx.lock").open("rb") as two:
        for lock in (one, two):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        c.guard()
        c.verify_stage()
        if verify_reference:
            verify_reference()
        cache = c.plans(profile / "profil")
        if old:
            require(not cache, "Le témoin 11.3 doit commencer avec un cache vide séparé")
        else:
            require(cache and cache == command["cache_before"], "Plans de départ différents")
        out = probe / "run"
        out.mkdir()
        output = out / "combined.mkv"
        settings = out / "settings"
        e.combine.configure(settings, "cuda-natif", grade=False)
        with (settings / "play.toml").open("a") as stream:
            stream.write('\n[updates]\nmode = "never"\n')
        replacements = {"--data-dir=": settings, "--stats=": out / "reader.tsv", "--bench-out=": out / "reader.toml",
                        "--keys=0.5:export-lossless=": output}
        stage = probe / "stage"
        if old:
            argv.remove("--trt-cache-only")  # seul le profil de référence froid autorise la construction
            replacements.update({"--model=": stage / "models/onnx" / c.SPAN,
                                 "--rife-model=": stage / "models/rife" / c.RIFE})
        argv[0] = str(stage / "kirari")
        for prefix, value in replacements.items():
            indices = [i for i, flag in enumerate(argv) if flag.startswith(prefix)]
            require(len(indices) == 1, f"Argument manquant ou ambigu : {prefix}")
            argv[indices[0]] = f"{prefix}{value}"
        env = e.player_environment(profile)
        env.pop("LD_PRELOAD", None)
        env.update(LD_LIBRARY_PATH=str(stage), SDL_VIDEODRIVER="wayland", KIRARI_AB_RIFE_D1_CRD="0")
        (out / "command.json").write_text(json.dumps({**command, "argv": argv, "cache_before": cache,
                                                        "stack": args.stack}, indent=2) + "\n")
        with (out / "reader.log").open("w") as stream:
            run = subprocess.run(argv, env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=900 if old else 180)
        (out / "reader.exit").write_text(f"{run.returncode}\n")
        require(run.returncode == 0 and output.is_file(), "Lecteur ou export en échec")
        c.verify_stage()
        c.guard()
        new_cache = c.plans(profile / "profil")
        if verify_reference:
            verify_reference()
            require(new_cache, "Aucun plan local produit par le témoin 11.3")
        else:
            require(new_cache == cache, "Plans changés pendant la sonde")
    log = (out / "reader.log").read_text(errors="replace")
    version = "110300" if old else "110500"
    require("export terminé : 47 images" in log and f"TensorRT {version} sur NVIDIA GeForce RTX 4070 Ti" in log,
            "Lecteur ou export inattendu")
    require("stabilisation temporelle light fusionnée" in log and "réseau à demi-taille" in log and
            re.search(r"export : [^\n]*RIFE ×2[^\n]*FP16 native", log), "Recette hybride différente")
    forbidden = r"DeviceLost|lecture sans elle|RIFE à la place|Vulkan à la place"
    if not old:
        forbidden += r"|construction de aji-v3-"
    require(not re.search(forbidden, log, re.I),
            "Erreur, construction ou repli détectés")
    evidence = probe_evidence(log)
    evidence["format"] = check_ffv1(output, PREVIOUS / "combined.mkv", evidence["hashes"])
    evidence["pts_ms"] = 501
    evidence["pre_ffv1_equals_decoded_f25"] = True
    evidence["stack"] = args.stack
    evidence["cache_unchanged"] = cache == new_cache
    if old:
        evidence["cache_after"] = new_cache
        current = json.loads((PROBE / "run/result.json").read_text())["hashes"]
        evidence["rgb_f25_same_as_115"] = evidence["hashes"]["rgb-before"] == current["rgb-before"]
        evidence["yuv_f25_same_as_115"] = all(evidence["hashes"][f"prod-{name}"] == current[f"prod-{name}"] for name in NAMES)
    (out / "result.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print("Sonde terminée :", {key: evidence[key] for key in
          ("repeated_bit_exact", "new_renderers_bit_exact", "reproduces_inter_instance_dither_signature")})


if __name__ == "__main__":
    main()
