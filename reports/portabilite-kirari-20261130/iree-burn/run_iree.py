"""IREE 3.14.0 : import ONNX, compilation Vulkan/CPU, exécution CPU seule."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import zipfile

from graphs import GRAPHS, HERE, prepare, sha


WHEELS = {
    "compiler": "df19f8598fd90bdbdd5b5bc2aebb96a9b9059cbf2fb740c874eff4baea7c0955",
    "runtime": "cfbddc3a53346517327cd0d629842fbfb393f64b4b8743f03a59ec3e95012a52",
}
NATIVE = "iree/compiler/_mlir_libs/"
LARGE_LIB = NATIVE + "libIREECompiler.so"
MAX_LIB_BYTES = 332_139_496
MAX_UNPACK = 22 * 1024**2


def unpack(kind, prefix):
    wheel, = (HERE / ".tools").glob(f"iree_base_{kind}-3.14.0-cp312-abi3-*.whl")
    if sha(wheel) != WHEELS[kind]:
        raise ValueError(f"Empreinte d'archive inattendue : {wheel.name}")
    native_fd = None
    with zipfile.ZipFile(wheel) as archive:
        picked = [e for e in archive.infolist() if e.filename != LARGE_LIB and (
            kind == "compiler" and e.filename.startswith("iree/") or
            kind == "runtime" and (e.filename.startswith(("iree/runtime/", "iree/_runtime/")) or e.filename in {
                "iree/_runtime_libs/__init__.py", "iree/_runtime_libs/_runtime.abi3.so",
                "iree/_runtime_libs/version.py"}))]
        if sum(e.file_size for e in picked) > MAX_UNPACK:
            raise ValueError(f"Extraction hors cap : {kind}")
        for entry in picked:
            target = prefix / entry.filename
            target.parent.mkdir(parents=True, exist_ok=True)
            # Ne pas tronquer une extension native déjà mappée par un autre prévol.
            with archive.open(entry) as source:
                expected = hashlib.file_digest(source, "sha256").hexdigest()
            if target.is_file() and not target.is_symlink() and sha(target) == expected:
                continue
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as temporary:
                staged = Path(temporary.name)
                try:
                    with archive.open(entry) as source:
                        shutil.copyfileobj(source, temporary)
                    temporary.flush()
                    staged.chmod((entry.external_attr >> 16) & 0o777)
                    staged.replace(target)
                finally:
                    staged.unlink(missing_ok=True)
        if kind == "compiler":
            # La bibliothèque officielle pèse 317 Mio. Le memfd n'écrit pas de copie sur disque.
            if archive.getinfo(LARGE_LIB).file_size != MAX_LIB_BYTES:
                raise ValueError("Taille de la bibliothèque IREE inattendue")
            native_fd = os.memfd_create("kirari-libIREECompiler-3.14.0", os.MFD_CLOEXEC)
            with archive.open(LARGE_LIB) as source, os.fdopen(native_fd, "wb", closefd=False) as dest:
                shutil.copyfileobj(source, dest, length=1024**2)
            target = prefix / LARGE_LIB
            if target.is_symlink():
                target.unlink()
            target.symlink_to(f"/proc/{os.getpid()}/fd/{native_fd}")
    return native_fd


def invoke(command, log, prefix, timeout=90):
    cmd = [str(v) for v in command]
    env = {**os.environ, "PYTHONPATH": str(prefix), "PYTHONDONTWRITEBYTECODE": "1"}
    print(shlex.join(cmd), flush=True)
    with log.open("w") as stream:
        stream.write(shlex.join(cmd) + "\n")
        stream.flush()
        try:
            completed = subprocess.run(cmd, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                       timeout=timeout, check=False)
            return completed.returncode
        except subprocess.TimeoutExpired:
            stream.write(f"\nDélai de {timeout} s dépassé.\n")
            return 124


def result(status, log, artifact=None):
    facts = {"returncode": status, "log": log.name}
    if status == 0 and artifact is not None:
        if not artifact.is_file() or not artifact.stat().st_size:
            raise ValueError(f"Le résultat annoncé est vide : {artifact}")
        facts.update(artifact=artifact.name, bytes=artifact.stat().st_size, sha256=sha(artifact))
    return facts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("graphs", nargs="*", choices=[*GRAPHS], default=None)
    p.add_argument("--cpu", action="store_true", help="produire aussi un VMFB llvm-cpu")
    p.add_argument("--vulkan-target", default="ada", help="architecture cible, aucune carte ouverte")
    p.add_argument("--vulkan-extra", action="append", default=[], help="option additionnelle du compilateur")
    p.add_argument("--help-compiler", action="store_true")
    p.add_argument("--timeout", type=int, default=90)
    args = p.parse_args()
    prefix = HERE / ".tools" / "unpacked"
    out = HERE / "artifacts"
    out.mkdir(exist_ok=True)
    native_fd = unpack("compiler", prefix)
    failures = 0
    report_path = out / "iree-compilation.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    try:
        compile_cli = prefix / NATIVE / "iree-compile"
        rc = invoke([compile_cli, "--version"], out / "iree-version.log", prefix)
        if rc != 0:
            raise RuntimeError("iree-compile --version a échoué")
        if args.help_compiler:
            return invoke([compile_cli, "--help-hidden"], out / "iree-help.log", prefix)
        for name in args.graphs or GRAPHS:
            source, facts = prepare(name, out)
            report[name] = {**report.get(name, {}), **facts}
            facts = report[name]
            mlir = out / f"{name}.mlir"
            log = out / f"{name}-import.log"
            cmd = [sys.executable, "-m", "iree.compiler.tools.import_onnx", source, "-o", mlir]
            rc = invoke(cmd, log, prefix, args.timeout)
            facts["import"] = result(rc, log, mlir)
            failures += rc != 0
            if rc != 0:
                continue
            target_flag = [] if args.vulkan_target == "generic" else [f"--iree-vulkan-target={args.vulkan_target}"]
            targets = {f"vulkan-{args.vulkan_target}": ["--iree-hal-target-device=vulkan",
                       *target_flag, "--iree-vulkan-dispatch-abi=all", *args.vulkan_extra]}
            if args.cpu:
                targets["llvm-cpu"] = ["--iree-hal-target-device=local",
                                      "--iree-hal-local-target-device-backends=llvm-cpu",
                                      "--iree-llvmcpu-target-cpu=host"]
            for name_target, flags in targets.items():
                vmfb = out / f"{name}-{name_target}.vmfb"
                log = out / f"{name}-{name_target}.log"
                rc = invoke([compile_cli, *flags, mlir, "-o", vmfb], log, prefix, args.timeout)
                facts[name_target] = result(rc, log, vmfb)
                failures += rc != 0
            (out / "iree-compilation.json").write_text(json.dumps(report, indent=2) + "\n")
    finally:
        os.close(native_fd)
        (prefix / LARGE_LIB).unlink(missing_ok=True)
        (out / "iree-compilation.json").write_text(json.dumps(report, indent=2) + "\n")
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(main())
