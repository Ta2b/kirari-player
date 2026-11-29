#!/usr/bin/env python3
"""Liste blanche commune aux publications Linux et Windows (sans extraction)."""
import hashlib
from pathlib import Path
import subprocess
import sys
import tarfile
import tomllib

from make_prebuilt_bundle import MAX_MANIFEST, MAX_PLAN, PORTABLE, SIGNATURE, SHA256, TAG


def check(path):
    modules = {"kirari_backend_tensorrt.so": "linux", "kirari_backend_tensorrt.dll": "windows"}
    platform = None
    seen = set()
    manifest = signature = None
    plans = {}
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            name = member.name.removeprefix("./").rstrip("/")
            if name in ("", ".", "prebuilt") and member.isdir():
                continue
            if name in seen or not member.isfile():
                raise ValueError(f"{name} : membre dupliqué ou non régulier")
            seen.add(name)
            if name in modules and platform is None:
                platform = modules[name]
            elif name == "prebuilt/plans.toml" and 0 < member.size <= MAX_MANIFEST:
                manifest = tomllib.loads(archive.extractfile(member).read().decode("utf-8"))
            elif name == "prebuilt/plans.toml.sig" and 0 < member.size <= 512:
                signature = archive.extractfile(member).read()
            elif name.startswith("prebuilt/") and PORTABLE.fullmatch(name.removeprefix("prebuilt/")) and 0 < member.size <= MAX_PLAN:
                digest = hashlib.sha256()
                stream = archive.extractfile(member)
                while chunk := stream.read(1 << 20):
                    digest.update(chunk)
                plans[name.removeprefix("prebuilt/")] = (member.size, digest.hexdigest())
            else:
                raise ValueError(f"{path} contient autre chose que notre module et ses plans : {name}")
    if platform is None:
        raise ValueError(f"{path} : le module kirari_backend_tensorrt est absent")
    if plans or manifest is not None or signature is not None:
        if (not isinstance(manifest, dict) or set(manifest) != {"version", "tag", "plan"}
                or type(manifest["version"]) is not int or manifest["version"] != 1 or not TAG.fullmatch(manifest["tag"])
                or not isinstance(manifest["plan"], list) or not plans
                or not signature or not SIGNATURE.fullmatch(signature)):
            raise ValueError("manifeste des plans préconstruits absent ou invalide")
        declared = {}
        for entry in manifest["plan"]:
            if (not isinstance(entry, dict) or set(entry) != {"name", "size", "sha256"} or entry["name"] in declared
                    or type(entry["size"]) is not int
                    or not PORTABLE.fullmatch(entry["name"]) or not SHA256.fullmatch(entry["sha256"])):
                raise ValueError("entrée de plan invalide ou dupliquée")
            declared[entry["name"]] = (entry["size"], entry["sha256"])
        if declared != plans:
            raise ValueError("plans préconstruits différents de leur manifeste")
    return platform


def main():
    if len(sys.argv) != 3:
        print("check-engine-archive.py <archive.tar.gz> <engines.lock>", file=sys.stderr)
        return 1
    path = Path(sys.argv[1])
    here = Path(__file__).resolve().parent
    try:
        platform = check(path)
        for expected in ("linux", "windows"):
            if path.name == f"kirari-engine-tensorrt-{expected}-x64.tar.gz" and expected != platform:
                raise ValueError(f"{path} : module de la mauvaise plateforme")
        lock = Path(sys.argv[2])
        subprocess.run([sys.executable, str(here / "check-vendor.py"), "--lock-only", platform, str(lock)], check=True)
    except (OSError, tarfile.TarError, ValueError, TypeError, subprocess.CalledProcessError) as error:
        print(error, file=sys.stderr)
        return 1
    print(f"{path} : module Kirari, constructeur acquis depuis NVIDIA")
    return 0


if __name__ == "__main__":
    sys.exit(main())
