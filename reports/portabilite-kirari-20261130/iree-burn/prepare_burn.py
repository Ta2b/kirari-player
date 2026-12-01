"""Prépare les ONNX Burn et rejoue un exécuteur compilé contre les fixtures communes (RAM, FP16 strict)."""
import argparse
import json
import mmap
import os
from pathlib import Path
import shutil
import subprocess
import sys
import re
from contextlib import nullcontext

import numpy as np
from graphs import GRAPHS, HERE, prepare, sha
from qualify_cpu import measure
from qualify_vulkan import gpu_locks, reference

sys.path.insert(0, str(HERE.parent))
from fixture_oracle import authenticate, payload

PROBE = HERE / "burn-probe"
IDS = {"temporalfix": "temporalfix-b2", "span": "span-c64-b4", "rife": "rife425-b4"}


def canonical_pci(value):
    match = re.fullmatch(r"(?i)([0-9a-f]{1,8}):([0-9a-f]{2}):([0-9a-f]{2})\.([0-7])", value)
    if not match:
        raise ValueError("PCI physique domain:bus:device.function attendu")
    domain, bus, device, function = (int(x, 16) for x in match.groups())
    return f"{domain:04x}:{bus:02x}:{device:02x}.{function:x}"


def prepare_models():
    directory = PROBE / "models"
    directory.mkdir(exist_ok=True)
    facts = {}
    for name in GRAPHS:
        source, record = prepare(name, HERE / "artifacts")
        target = directory / f"{name}.onnx"
        if not target.exists():
            with source.open("rb") as a, target.open("xb") as b:
                shutil.copyfileobj(a, b)
        if sha(target) != record["sha256_effective"]:
            raise ValueError(f"ONNX Burn modifié : {target}")
        facts[name] = {**record, "burn_input": str(target.relative_to(HERE))}
    (directory / "manifest.json").write_text(json.dumps(facts, indent=2) + "\n")
    return facts


def run_case(args, facts):
    case_id = IDS[args.case]
    case = next(c for c in json.loads((HERE.parent / "fixtures.json").read_text())["cases"] if c["id"] == case_id)
    model, input_name = authenticate(case)
    values = payload(case)
    expected, input_sha = reference(case, model, input_name, values)
    if not args.binary.is_file():
        raise ValueError("Exécuteur Burn compilé requis")
    report = {"case": case_id, "status": "not-run", "backend": args.backend, "timeout_seconds": args.timeout,
              "dtype": "f16", "model_sha256": case["sha256"], "input_sha256": input_sha,
              "imported_sha256": facts[args.case]["sha256_effective"], "binary_sha256": sha(args.binary)}
    fd_in = os.memfd_create("kirari-burn-f16-in", os.MFD_CLOEXEC)
    fd_out = os.memfd_create("kirari-burn-f16-out", os.MFD_CLOEXEC)
    try:
        with os.fdopen(fd_in, "wb", closefd=False) as dest:
            dest.write(memoryview(values).cast("B"))
        command = [str(args.binary.resolve()), args.case, args.backend,
                   f"/proc/self/fd/{fd_in}", f"/proc/self/fd/{fd_out}"]
        if args.backend == "vulkan":
            command += ["--execute-vulkan", str(args.gpu_index), args.expect_device_name, args.expect_pci]
        context = gpu_locks() if args.backend == "vulkan" else nullcontext()
        env = {**os.environ, "RUST_LOG": "warn", "RAYON_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
        cwd = None
        if args.backend == "vulkan":
            # Qualité seule : tuning interne normal autorisé, cache privé neuf et non réutilisé
            # pour une future mesure de performance. Un cwd hors Cargo force le cache XDG isolé.
            cwd = args.runtime_dir.resolve()
            cwd.mkdir(exist_ok=False)
            for subdir in ("cache", "config", "data", "tmp"):
                (cwd / subdir).mkdir()
            env.update(XDG_CACHE_HOME=str(cwd / "cache"), XDG_CONFIG_HOME=str(cwd / "config"),
                       XDG_DATA_HOME=str(cwd / "data"), TMPDIR=str(cwd / "tmp"),
                       BURN_CACHE_DIR=str(cwd / "cache" / "burn"), CUBECL_ENVIRONMENT_RECORDS="off")
            report["private_runtime_dir"] = str(cwd)
            report["autotune"] = "normal-internal-only; no measured performance verdict; do not reuse this cache for timing"
        with context:
            completed = subprocess.run(command, pass_fds=(fd_in, fd_out), timeout=args.timeout,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
                                       env=env, cwd=cwd)
        report["returncode"] = completed.returncode
        report["log"] = completed.stdout.decode("utf-8", errors="replace")
        if completed.returncode != 0:
            raise RuntimeError("Exécuteur Burn en échec (voir journal)")
        if os.fstat(fd_out).st_size != expected.size * 2:
            raise ValueError("Longueur de sortie FP16 non conforme")
        with mmap.mmap(fd_out, 0, access=mmap.ACCESS_READ) as mapped:
            actual = np.frombuffer(mapped, dtype="<f2").reshape(expected.shape)
            report["difference"] = measure(actual, expected)
            del actual
        report["status"] = "vulkan-block-only-no-activation-gate" if args.backend == "vulkan" else "flex-cpu-only"
    except Exception as exc:
        report["status"] = args.backend + "-failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        if isinstance(exc, subprocess.TimeoutExpired) and exc.stdout:
            report["log"] = exc.stdout.decode("utf-8", errors="replace")
    finally:
        os.close(fd_in)
        os.close(fd_out)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", type=Path, help="exécuter ce binaire ; sinon préparer seulement les modèles")
    p.add_argument("--case", choices=IDS)
    p.add_argument("--backend", choices=["flex", "vulkan"], default="flex")
    p.add_argument("--execute-vulkan", action="store_true")
    p.add_argument("--gpu-index", type=int)
    p.add_argument("--expect-device-name")
    p.add_argument("--expect-pci")
    p.add_argument("--runtime-dir", type=Path, help="nouveau répertoire privé dans le scratch /dev/shm/kirari-burn-* pour Vulkan")
    p.add_argument("--timeout", type=int, default=120, help="délai maximum du processus d'inférence")
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    if args.binary and not args.case:
        p.error("--binary exige --case")
    if not 1 <= args.timeout <= 120:
        p.error("Délai de 1 à 120 s requis")
    if args.backend == "vulkan" and (not args.binary or not args.execute_vulkan or args.gpu_index is None or
              args.gpu_index < 0 or not args.expect_device_name or not args.expect_pci or not args.runtime_dir):
        p.error("Vulkan requiert exécution explicite, indice, nom, PCI, nouveau cache privé et créneau GPU")
    if args.expect_pci:
        try:
            args.expect_pci = canonical_pci(args.expect_pci)
        except ValueError as e:
            p.error(str(e))
    if args.runtime_dir:
        private = args.runtime_dir.resolve()
        if (private.exists() or private.parent.parent != Path("/dev/shm") or
                not private.parent.name.startswith("kirari-burn-")):
            p.error("Le répertoire runtime doit être neuf, directement sous /dev/shm/kirari-burn-*")
    if args.backend == "flex" and (args.execute_vulkan or args.gpu_index is not None or args.expect_device_name or args.expect_pci or args.runtime_dir):
        p.error("Les informations GPU ne s'appliquent qu'à Vulkan")
    if args.report and (args.report.exists() or not args.report.resolve().is_relative_to(HERE)):
        p.error("Nouveau rapport sous iree-burn requis")
    facts = prepare_models()
    if args.binary:
        report = run_case(args, facts)
    else:
        report = {"status": "authenticated-onnx-prepared-not-imported", "graphs": facts}
    text = json.dumps(report, indent=2) + "\n"
    if args.report:
        with args.report.open("x") as f:
            f.write(text)
    print(text, end="")
    return int(report["status"].endswith("-failed"))


if __name__ == "__main__":
    raise SystemExit(main())
