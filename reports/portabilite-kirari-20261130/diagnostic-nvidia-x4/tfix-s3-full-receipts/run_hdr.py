#!/usr/bin/env python3
"""Qualification Strong pleine taille HDR ×4, avec profil et cache privés."""

import argparse
import fcntl
import importlib.util
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import check

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import qualify_profile_rc11 as rc11

spec = importlib.util.spec_from_file_location("span_ahead_profile", HERE.parent / "span-b-ahead/run.py")
span_profile = importlib.util.module_from_spec(spec)
spec.loader.exec_module(span_profile)

OUT = rc11.UPGRADE / "tfix-s3-full-hdr-x4-durci-v1"
CANDIDATE_OUT = rc11.UPGRADE / "tfix-s3-full-hdr-x4-main-6a7fe551-v1"
CANDIDATE_SOURCE = rc11.UPGRADE / "builder-hardening-main-6a7fe551-GDKved"
CANDIDATE_REVISION = "6a7fe551b8b9d149272efc0d48335818050f08fb"
STACK_PATCH = check.ROOT / "reports/nvidia-stack-upgrade-20261130/kirari-stack115-candidate-6a7fe551.patch"
PAIR = {"app": "src/app/kirari", "module": "src/gpu/cuda/backend/kirari_backend_tensorrt.so"}
SIDECARS = (".sha256", ".build.log", ".layers.json")
BUILD = re.compile(r"\[prepare\] (\S+) (\d+x\d+) : construction de (aji-v3-[0-9a-f]{64}\.engine)")
MODEL = "temporalfix_s3_v1_op18_fp16.onnx"
MIN_FREE_BYTES = 2 * 1024**3
MIN_FREE_VRAM_MIB = 4 * 1024
require, sha, dump = check.require, check.sha, rc11.dump


def engine_dir(root):
    return root / "profile/cache/kirari/engines"


def model_dir(root):
    return root / "profile/cache/kirari/modeles"


def plan_snapshot(directory):
    snapshot = {}
    for plan in sorted(directory.glob("*.engine")):
        record = {}
        for suffix in ("", *SIDECARS):
            path = plan.with_name(plan.name + suffix)
            require(path.is_file() and not path.is_symlink() and path.stat().st_size > 0,
                    f"plan ou reçu absent : {path}")
            record[suffix] = {"sha256": sha(path), "bytes": path.stat().st_size}
        tokens = plan.with_name(plan.name + ".sha256").read_text().split()
        require(len(tokens) == 3 and tokens[:2] == [record[""]["sha256"], str(record[""]["bytes"])] and
                re.fullmatch(r"-?\d+", tokens[2]),
                f"empreinte du plan différente : {plan.name}")
        snapshot[plan.name] = record
    return snapshot


def argv_for(root, dest, warm):
    args = span_profile.launch_args(root, dest, span_profile.canonical_command(), False)
    return args if warm else [arg for arg in args if arg != "--trt-cache-only"]


def candidate_identity(path, expected_sha, builder_sha):
    require(re.fullmatch(r"[0-9a-f]{64}", expected_sha), "SHA du reçu de binôme attendu")
    require(path.is_file() and not path.is_symlink() and sha(path) == expected_sha,
            "reçu du binôme absent, modifié ou différent du SHA attendu")
    entry = check.load(path)
    source = CANDIDATE_SOURCE
    release = source / "build-release"
    require(entry["source_revision"] == CANDIDATE_REVISION ==
            (source / ".kirari-source-revision").read_text().strip(), "révision du binôme différente")
    cache = release / "CMakeCache.txt"
    commands = release / "compile_commands.json"
    versions = source / "tools/release/versions.env"
    for path, key in ((source / "conform-main.patch", "patch_sha256"), (STACK_PATCH, "stack_patch_sha256"),
                      (cache, "cmake_cache_sha256"), (commands, "compile_commands_sha256"),
                      (versions, "versions_sha256")):
        require(sha(path) == entry[key], f"identité source/configuration différente : {key}")
    cfg = dict(re.findall(r"(?m)^(\w+):\w+=(.*)$", cache.read_text()))
    require(cfg.get("CMAKE_HOME_DIRECTORY") == str(source) and cfg.get("CMAKE_BUILD_TYPE") == "Release" and
            cfg.get("KIRARI_WITH_CUDA") == cfg.get("KIRARI_TRTEXEC_RAW_VENDOR") == "ON",
            "binôme hors Release CUDA avec constructeur officiel brut")
    expected_pins = {
        "TENSORRT_LIBS_VERSION": "11.5.0.63", "TENSORRT_LINUX_BUILDER_SHA256": builder_sha,
    }
    pins = dict(re.findall(r"(?m)^(\w+)=(.*)$", versions.read_text()))
    require(all(pins.get(key) == value for key, value in expected_pins.items()),
            "version TensorRT ou constructeur épinglé différents de la recette HDR ×4")
    require(sha(Path(cfg["KIRARI_TRTEXEC"])) == builder_sha, "constructeur configuré différent")
    header = Path(cfg["KIRARI_TENSORRT_INCLUDE_DIR"]) / "NvInferVersion.h"
    markers = dict(re.findall(r"(?m)^#define TRT_(MAJOR|MINOR|PATCH|BUILD)_ENTERPRISE (\d+)", header.read_text()))
    require(markers == {"MAJOR": "11", "MINOR": "5", "PATCH": "0", "BUILD": "63"}, "en-têtes TensorRT différents")
    entry_file = source / "src/gpu/cuda/backend/entry.cpp"
    line, = [unit["command"] for unit in check.load(commands) if Path(unit["file"]) == entry_file]
    flags = shlex.split(line)
    require("-DKIRARI_TRTEXEC_RAW_VENDOR" in flags and "-DKIRARI_TRTEXEC_NO_FALLBACK" in flags and
            f'-DKIRARI_TRTEXEC_SHA256="{builder_sha}"' in flags, "module compilé avec un autre constructeur")
    for name, file_name in PAIR.items():
        binary = release / file_name
        require(binary.is_file() and binary.resolve() == binary and sha(binary) == entry[name + "_sha256"],
                f"binaire différent du binôme déclaré : {name}")
        entry[name] = str(binary)
    return entry


def verify_candidate_linkage(root):
    stage = root / "stage"
    env = {key: value for key, value in os.environ.items() if not key.startswith("LD_")}
    env["LD_LIBRARY_PATH"] = f"{stage / 'lib'}:{root / 'runtime'}"
    for name in ("kirari", "kirari_backend_tensorrt.so"):
        links = subprocess.check_output(["ldd", stage / name], env=env, text=True, timeout=10)
        require("not found" not in links, f"bibliothèque manquante : {name}")
        if name == "kirari_backend_tensorrt.so":
            require(f"libnvinfer.so.11 => {root / 'runtime/libnvinfer.so.11'} " in links,
                    "le module ne résout pas le runtime TensorRT privé")


def verify_identity(root, receipt):
    for name in ("app", "module"):
        staged = root / "stage" / {"app": "kirari", "module": "kirari_backend_tensorrt.so"}[name]
        require(sha(staged) == receipt["hardened"][name + "_sha256"], f"binaire durci différent : {name}")
    for name, digest in receipt["runtime_sha256"].items():
        path = Path(receipt["official_builder"]) if name == "trtexec" else root / "runtime" / name
        require(sha(path) == digest, f"composant NVIDIA différent : {name}")
    assets = root / "stage/models/temporalfix"
    require(sha(assets / MODEL) == check.S3, "poids source S3 différents")
    settings = root / "profile/settings"
    require(sha(settings / "play.toml") == receipt["test_profile_sha256"], "profil privé modifié")
    lut_name = tomllib.loads((settings / "play.toml").read_text())["grade"]["look"]
    require(Path(lut_name).name == lut_name and sha(settings / "luts" / lut_name) == receipt["lut_sha256"],
            "LUT privée différente")
    require(sha(Path(receipt["source"])) == receipt["source_sha256"] and
            [sha(Path(path)) for path in receipt["models"]] == receipt["model_sha256"], "vidéo ou poids RC11 différents")


def prepare(root, candidate=None):
    base = span_profile.BASE
    receipt = rc11.load(base / "preflight.json")
    span_profile.verify_inputs(base, receipt)
    identity = (candidate_identity(*candidate, receipt["runtime_sha256"]["trtexec"]) if candidate else
                check.load(check.PRIVATE / "identity.json"))
    for name in ("app", "module"):
        require(sha(Path(identity[name])) == identity[name + "_sha256"], f"identité durcie altérée : {name}")
    initial = plan_snapshot(engine_dir(base))
    require(len(initial) == 11 and {name: row[""]["sha256"] for name, row in initial.items()}
            == receipt["cache_plan_sha256"], "témoin initial différent")
    full = check.load(check.PUBLIC / "full-contract.json")["full"]
    contracts = check.check(Path.home() / ".cache/kirari/modeles")
    inputs = {role: row["io"] for role, row in contracts["verified_bindings"].items()}
    require(set(inputs) == set(full["pieces"]) and len(inputs) == 5, "contrat S3 incomplet")
    require(shutil.disk_usage(root.parent).free >= MIN_FREE_BYTES, "moins de 2 Gio disponibles pour le banc")
    root.mkdir(mode=0o700)
    stage, runtime, profile = (root / name for name in ("stage", "runtime", "profile"))
    for folder in (stage, runtime, profile):
        folder.mkdir()
    for name in ("settings", "config", "state", "tmp"):
        (profile / name).mkdir()
    for name in ("cache", "data"):
        shutil.copytree(base / "profile" / name, profile / name)
    for name in ("engines.lock", "fonts", "kirari.png", "lib", "luts", "models"):
        target = (base / "stage" / name).resolve(strict=True)
        (stage / name).symlink_to(target, target_is_directory=target.is_dir())
    shutil.copy2(identity["app"], stage / "kirari")
    shutil.copy2(identity["module"], stage / "kirari_backend_tensorrt.so")
    vendor = Path(receipt["module_dir"])
    for name in receipt["runtime_sha256"]:
        if name != "trtexec":
            (runtime / name).symlink_to((vendor / name).resolve(strict=True))
    if candidate:
        verify_candidate_linkage(root)
    for path in engine_dir(root).glob("aji-timing-*.cache"):
        path.unlink()
    require(plan_snapshot(engine_dir(root)) == initial, "reçus du clone différents")
    require(all(not (model_dir(root) / piece["name"]).exists() for piece in full["pieces"].values()),
            "le clone contiendrait déjà des dérivés S3 pleine taille")
    settings = profile / "settings"
    shutil.copy2(base / "profile/settings/settings.toml", settings / "settings.toml")
    (settings / "luts").symlink_to(profile / "data/kirari/luts", target_is_directory=True)
    original = (base / "profile/settings/play.toml").read_text()
    expected = tomllib.loads(original)
    expected["image"].update(temporal_fix="strong", temporal_fix_full=True)
    expected["engines"]["install_dir"] = str(settings / "moteurs")
    edit = rc11.fixed.reader.setting
    text = edit(original, "image", "temporal_fix", '"strong"')
    text = edit(text, "image", "temporal_fix_full", "true")
    text = edit(text, "engines", "install_dir", json.dumps(expected["engines"]["install_dir"]))
    require(tomllib.loads(text) == expected and expected["grade"]["grade_before_warp"] and
            expected["image"]["span_precision"] == "balanced", "autre modification de la recette")
    (settings / "play.toml").write_text(text)
    receipt.update(hardened=identity, official_builder=str((vendor / "trtexec").resolve(strict=True)),
                   seed=initial, full=full, io=inputs, test_profile_sha256=sha(settings / "play.toml"),
                   disk_free_bytes=shutil.disk_usage(root).free, gpu_accessed=False)
    if candidate:
        receipt["candidate_receipt_sha256"] = candidate[1]
    verify_identity(root, receipt)
    preview = root / "cold"
    cold, warm = (argv_for(root, preview, item) for item in (False, True))
    require(cold == [arg for arg in warm if arg != "--trt-cache-only"] and cold[2] == receipt["source"],
            "les deux commandes divergent du témoin")
    dump(root / "planned-commands.json", {"cold": cold, "warm": argv_for(root, root / "warm", True)})
    dump(root / "preflight.json", receipt)
    print(f"Prévol CPU · 11 plans et reçus privés · 5 rôles S3 absents et authentifiés · {root}")


def constructed_roles(log, full):
    expected = {piece["name"].removesuffix(".onnx"): role for role, piece in full["pieces"].items()}
    roles = {}
    for stem, shape, name in BUILD.findall(log):
        require(stem in expected, f"construction étrangère : {stem}")
        role = expected[stem]
        require(role not in roles and shape == full["pieces"][role]["shape"], f"rôle dupliqué ou forme différente : {role}")
        require(name not in roles.values(), f"collision de clé : {name}")
        roles[role] = name
    return roles


def validate_receipts(root, receipt, log, after):
    full, seed = receipt["full"], receipt["seed"]
    roles = constructed_roles(log, full)
    require(set(roles) == set(full["pieces"]) and set(roles.values()) == after.keys() - seed.keys(),
            "les cinq constructions S3 attendues sont absentes")
    models = model_dir(root)
    for name, digest in full["manifests"].items():
        require(sha(models / name) == digest, f"manifeste différent : {name}")
    for role, name in roles.items():
        piece = full["pieces"][role]
        onnx = models / piece["name"]
        require(sha(onnx) == piece["sha256"], f"dérivé ONNX différent : {role}")
        journal = engine_dir(root) / (name + ".build.log")
        check.check_build_log(journal, piece["name"])
        lines = journal.read_text().splitlines()
        arguments = shlex.split(lines[0].split(" # ", 1)[1])
        require(Path(arguments[0]) == root / "stage/trtexec" and f"--onnx={onnx}" in arguments and
                "--skipInference" in arguments and "--profilingVerbosity=detailed" in arguments and
                any(arg.startswith("--exportLayerInfo=") for arg in arguments) and
                lines[-1].startswith("[kirari] trtexec : code 0 "), f"constructeur ou commande différente : {role}")
        io, layers = check.inspect_layer(engine_dir(root) / (name + ".layers.json"))
        require(io == receipt["io"][role], f"contrat du moteur différent : {role}")
        roles[role] = {"plan": name, "layers": layers, "io": io, "receipt": after[name]}
    return roles


def validate_reader(dest, log, grid):
    data = tomllib.loads((dest / "reader.toml").read_text())
    require(data["engine"] == "tensorrt" and data["work_height"] == 1080 and
            data["span_variant"] == "FP16 native" and data["rife_model"] == "rife_v4.25.onnx" and
            "RTX 4070 Ti" in data["gpu"] and "TensorRT 110500" in log and
            "depuis stage/kirari_backend_tensorrt.so" in log and
            "SPAN FP16 natif chargé" in log and "sortie flot et masque" in log and
            re.search(r"RIFE ×4 · rife_v4\.25(?: fused| fusionné)? · HDR · SPAN ×2 · [^\n]*1920x1080 → 3840x2160", log),
            "voie NVIDIA SPAN Balanced + RIFE mouvement ×4 absente")
    app = [line for line in log.splitlines() if "stabilisation temporelle strong fusionnée :" in line]
    engine = [line for line in log.splitlines() if "TemporalFix fusionné chargé : réseau" in line]
    require(len(app) == len(engine) == 1 and app[0].endswith(f"{MODEL} en 1920x1080") and
            engine[0].endswith("réseau 1920×1080"), "TemporalFix Strong pleine taille absent")
    tf, = re.findall(r"stabilisation temporelle : (\d+) passes, (\d+) reflétées à un bord, (\d+) ingestions brutes encodées une fois", log)
    graph, = re.findall(r"TemporalFix fusionné : graphes CUDA, (\d+) rejeux, (\d+) captures, (\d+) refusées, (\d+) rejeux refusés, (\d+) lancements directs faute de place", log)
    passes, mirrored, encodes = map(int, tf)
    replays, captures, refused, replay_refused, direct = map(int, graph)
    require(passes > 0 and encodes > 0 and mirrored <= passes and replays > 0 and refused == replay_refused == 0,
            "TFix ou rejeu CUDA absent ou refusé")
    rife, = re.findall(r"RIFE mouvement : (\d+) passes", log)
    require(int(rife) > 0, "RIFE mouvement inactif")
    rows = data["gpu_stage"]
    stages = {row["name"]: row for row in rows}
    require(len(stages) == len(rows), "timings GPU ambigus")
    models = rc11.fixed.campaign.model_stages(stages, "nvidia")
    require(models["tfix_window"]["count"] == passes and models["tfix_encode"]["count"] == encodes and
            all(row["count"] > 0 and all(math.isfinite(row[key]) and row[key] > 0
                                         for key in ("median_ms", "p95_ms", "total_ms")) for row in models.values()),
            "timings GPU incomplets")
    grade = rc11.fixed.reader.grade_evidence(log)
    require(grade["hdr10"] and grade["source"] and grade["gpu_approx_sum_ms"] > 0, "grade HDR avant warp absent")
    presentation = rc11.fixed.reader.presentation_evidence(str(dest / "frames"))
    require(not rc11.fixed.reader.presentation_validation(presentation, data) and
            abs(presentation["screen_hz"] - rc11.fixed.EXPECTED_HZ) < 0.5, "présentation Wayland non qualifiée")
    cadence = rc11.fixed.pts_evidence(dest, grid, presentation)
    require(all(not row["outside_grid"] and row["phase_counts"][1] + row["phase_counts"][3] > 0
                for row in cadence.values()), "instants ×4 hors grille ou absents")
    return {"temporalfix": {"passes": passes, "edges": mirrored, "encodes": encodes, "replays": replays,
                            "captures": captures, "direct": direct},
            "rife": int(rife), "grade": grade, "presentation": presentation, "cadence": cadence,
            "coverage": rc11.fixed.requested_window_coverage(grid, presentation), "gpu_stages": models, "reader": data}


def run_phase(root, receipt, warm, grid, previous):
    dest = root / ("warm" if warm else "cold")
    dest.mkdir()
    stage, profile = root / "stage", root / "profile"
    builder = stage / "trtexec"
    require(not builder.exists() and not builder.is_symlink(), "constructeur inattendu dans le stage privé")
    argv = argv_for(root, dest, warm)
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("KIRARI_", "LD_"))}
    env.update(HOME=str(profile), TMPDIR=str(profile / "tmp"), TMP=str(profile / "tmp"), TEMP=str(profile / "tmp"),
               XDG_DATA_HOME=str(profile / "data"), XDG_CONFIG_HOME=str(profile / "config"),
               XDG_CACHE_HOME=str(profile / "cache"), XDG_STATE_HOME=str(profile / "state"),
               LD_LIBRARY_PATH=f"{stage / 'lib'}:{root / 'runtime'}", SDL_VIDEODRIVER="wayland")
    rc11.snapshot(dest / "gpu-before.csv")
    vram = int(subprocess.check_output(
        ["nvidia-smi", "--id=" + rc11.GPU, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True, timeout=10).strip())
    require(vram >= MIN_FREE_VRAM_MIB, f"VRAM libre {vram} Mio ; minimum {MIN_FREE_VRAM_MIB} Mio")
    require(shutil.disk_usage(profile / "tmp").free >= MIN_FREE_BYTES, "moins de 2 Gio pendant la qualification")
    dump(dest / "command.json", {"argv": argv, "builder": None if warm else receipt["official_builder"],
                                 "env_library_path": env["LD_LIBRARY_PATH"], "timeout_s": 90 if warm else 420,
                                 "vram_available_before_mib": vram})
    if not warm:
        builder.symlink_to(receipt["official_builder"])
    start = time.monotonic()
    try:
        rc11.fixed.common.player_run(argv, dest / "reader.log", 90 if warm else 420, env)
    finally:
        if not warm:
            builder.unlink()
    rc11.snapshot(dest / "gpu-after.csv")
    log = (dest / "reader.log").read_text()
    forbidden = r"DeviceLost|lecture sans elle|RIFE à la place|repli Vulkan|artefact réécrit|nouvel essai sans lui|stabilisation temporelle (?:fusionnée refusée|refusée)|RIFE fusionné indisponible"
    require(not re.search(forbidden, log, re.I), "repli ou reprise de construction")
    after = plan_snapshot(engine_dir(root))
    require(all(after.get(name) == record for name, record in previous.items()), "plan ou reçu précédent modifié")
    data = validate_reader(dest, log, grid)
    if warm:
        require("plans en cache uniquement, constructeur désactivé" in log and
                not constructed_roles(log, receipt["full"]) and after == previous and not builder.is_symlink() and
                not builder.exists(), "reprise chaude réécrite ou constructeur disponible")
    else:
        data["new_plans"] = validate_receipts(root, receipt, log, after)
    verify_identity(root, receipt)
    data.update(total_wall_s=time.monotonic() - start, plans_unchanged=len(previous), plans_total=len(after),
                mode="warm" if warm else "cold", vram_available_before_mib=vram,
                reader_log_sha256=sha(dest / "reader.log"))
    dump(dest / "result.json", data)
    return after


def exercise(root, candidate=None):
    receipt = check.load(root / "preflight.json")
    if candidate:
        require(receipt.get("candidate_receipt_sha256") == candidate[1] and receipt["hardened"] ==
                candidate_identity(*candidate, receipt["runtime_sha256"]["trtexec"]),
                "prévol et binôme du candidat différents")
    else:
        require("candidate_receipt_sha256" not in receipt, "ce prévol exige le reçu épinglé du candidat")
    verify_identity(root, receipt)
    require(plan_snapshot(engine_dir(root)) == receipt["seed"], "clone utilisé, recréer un profil neuf")
    require(not any((root / name).exists() for name in ("cold", "warm", "refusal.json", "result.json")),
            "sortie existante")
    source_info, grid = rc11.fixed.source_grid(Path(receipt["source"]))
    require(source_info["rate"] == receipt["input_rate"] and receipt["factor"] == 4, "grille source différente")
    lock_path = Path("/run/user/1000/kirari-banc-zml-1000.lock")
    with lock_path.open("rb") as first, rc11.SECONDARY_LOCK.open("rb") as second:
        for lock in (first, second):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            rc11.fixed.common.graphics_preflight(root)
            after = run_phase(root, receipt, False, grid, receipt["seed"])
            run_phase(root, receipt, True, grid, after)
        except Exception as error:
            dump(root / "refusal.json", {"reason": str(error), "gpu_path_invoked": True})
            raise
        dump(root / "result.json", {"completed": True, "cold": check.load(root / "cold/result.json"),
                                    "warm": check.load(root / "warm/result.json"), "plan_counts": [11, 16, 16],
                                    "driver": rc11.DRIVER, "device": rc11.GPU,
                                    "app_sha256": receipt["hardened"]["app_sha256"],
                                    "module_sha256": receipt["hardened"]["module_sha256"],
                                    "candidate_receipt_sha256": receipt.get("candidate_receipt_sha256")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--prepare", action="store_true", help="prévol CPU et clone privé")
    modes.add_argument("--local-authorized", action="store_true", help="deux lectures RTX après coordination")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--candidate-receipt", type=Path, help="attestation du binôme Release origin/main")
    parser.add_argument("--candidate-receipt-sha256", help="empreinte attendue de cette attestation")
    options = parser.parse_args()
    require(bool(options.candidate_receipt) == bool(options.candidate_receipt_sha256),
            "fournir le reçu du candidat et son SHA ensemble")
    candidate = ((options.candidate_receipt.absolute(), options.candidate_receipt_sha256)
                 if options.candidate_receipt else None)
    root = (options.out or (CANDIDATE_OUT if candidate else OUT)).resolve()
    require(root.is_relative_to(rc11.UPGRADE) and root != rc11.UPGRADE and
            not root.is_relative_to(CANDIDATE_SOURCE), "sortie du banc hors espace privé")
    if options.prepare:
        prepare(root, candidate)
    else:
        exercise(root, candidate)


if __name__ == "__main__":
    main()
