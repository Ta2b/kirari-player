#!/usr/bin/env python3
"""Vérifie hors réseau les archives Windows RC11 et les éventuels fichiers NVIDIA du poste."""

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
UP = ROOT / "build/chantier-nvidia/upgrade-11.5-20261130"
APP_NAME = "kirari-windows-x64.zip"
ENGINE_NAME = "kirari-engine-tensorrt-windows-x64.tar.gz"
ENGINE_DLL = "kirari_backend_tensorrt.dll"
EXPECTED_EXPORTS = {"kirari_backend_abi", "kirari_backend_create", "kirari_backend_create_prebuilt_v1",
                    "kirari_backend_destroy", "kirari_backend_layout"}

sys.path.insert(0, str(ROOT / "reports/nvidia-stack-upgrade-20261130"))
from verify_rc11_index import COMMIT, ENGINE_TAGS, TAG, VERSION, asset_map, canonical, require, signature_matches


def load(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def verified_file(path, size, expected):
    require(path.is_file() and path.stat().st_size == size and sha(path) == expected, f"octets différents : {path}")
    return {"bytes": size, "sha256": expected}


def inspect_pe(tool, path):
    text = subprocess.check_output([tool, "--file-headers", "--coff-imports", "--coff-exports", str(path)],
                                   text=True, timeout=15)
    require("Machine: IMAGE_FILE_MACHINE_AMD64 (0x8664)" in text, f"PE AMD64 attendu : {path.name}")
    imports = re.findall(r"(?m)^(?:Import|DelayImport) \{\n\s*Name: (\S+)", text)
    exports = re.findall(r"(?m)^Export \{\n\s*Ordinal: \d+\n\s*Name: (\S+)", text)
    return {"machine": "AMD64", "sha256": sha(path), "imports": sorted(set(imports), key=str.casefold),
            "exports": sorted(set(exports))}


def cpu_audit(assets, receipts, tool):
    signed = receipts / "rc11-signed-publication-20261130"
    engine_res = receipts / "rc11-engine-publication-20261130" / ENGINE_TAGS["windows"]
    linux_res = receipts / "rc11-published-linux-smoke-20261130"
    index = signed / "engines-nvidia.lock"
    app_release = load(signed / "release.json")
    require(app_release["tag_name"] == TAG and load(signed / "tag.json")["object"]["sha"] == COMMIT,
            "tag applicatif différent")
    app_assets = asset_map(app_release["assets"])
    vendor_release = load(engine_res / "github.json")
    require(vendor_release["tag_name"] == ENGINE_TAGS["windows"], "tag moteur différent")
    vendor_assets = asset_map(vendor_release["assets"])
    for name in (index.name, "engines-nvidia.lock.sig"):
        record = app_assets[name]
        verified_file(signed / name, record["size"], record["digest"].removeprefix("sha256:"))
    require(signature_matches(index, signed / "engines-nvidia.lock.sig", ROOT / "src/app/CMakeLists.txt"),
            "signature Ed25519 du catalogue invalide")
    combined = tomllib.loads(index.read_text())
    win = [entry for entry in combined["engine"] if entry["platform"] == "windows"]
    require(combined["tag"] == TAG and len(win) == 1 and win[0]["version"] == VERSION, "version moteur signée différente")
    runtime = [entry for entry in combined["vendor_file"] if entry["platform"] == "windows"]
    require(len(runtime) == 14 and len({entry["name"] for entry in runtime}) == len(runtime), "inventaire NVIDIA différent")
    engine_lock = engine_res / "engines-nvidia.lock"
    record = vendor_assets[engine_lock.name]
    verified_file(engine_lock, record["size"], record["digest"].removeprefix("sha256:"))
    lock = tomllib.loads(engine_lock.read_text())
    require(lock["engine"] == win and canonical(lock["vendor_file"]) == canonical(runtime), "catalogue Windows différent")

    app_record = app_assets[APP_NAME]
    engine_record = vendor_assets[ENGINE_NAME]
    require(engine_record["browser_download_url"] == win[0]["url"] and engine_record["size"] == win[0]["size"] and
            engine_record["digest"] == "sha256:" + win[0]["sha256"], "archive moteur hors index signé")
    app_sha = app_record["digest"].removeprefix("sha256:")
    require(f"{app_sha}  {APP_NAME}" in (signed / "SHA256SUMS-windows.txt").read_text().splitlines(),
            "ZIP absent des sommes publiées")
    raw = {APP_NAME: verified_file(assets / APP_NAME, app_record["size"], app_sha),
           ENGINE_NAME: verified_file(assets / ENGINE_NAME, win[0]["size"], win[0]["sha256"])}

    models = load(linux_res / "asset-inventory.json")["models"]
    with tempfile.TemporaryDirectory(prefix="kirari-rc11-win-pe-") as temp, \
            zipfile.ZipFile(assets / APP_NAME) as app, tarfile.open(assets / ENGINE_NAME, "r:gz") as engine:
        temp = Path(temp)
        app_files = app.namelist()
        require(len(app_files) == len(set(app_files)), "chemins ZIP dupliqués")
        require(app.read("kirari/engines.lock") == engine_lock.read_bytes(), "catalogue embarqué différent")
        forbidden = {row["name"].casefold() for row in runtime} | {ENGINE_DLL}
        require(not (forbidden & {Path(path).name.casefold() for path in app_files}), "actif NVIDIA embarqué dans le ZIP")
        onnx = {Path(path).name: digest(app.read(path)) for path in app_files if path.endswith(".onnx")}
        require(onnx == models, "poids Windows différents du témoin Linux")
        members = [member for member in engine.getmembers() if not member.isdir()]
        require(len(members) == 1 and members[0].isfile() and members[0].name in (ENGINE_DLL, f"./{ENGINE_DLL}"),
                "l’archive moteur doit contenir seulement le module PE")
        files = {name: app.read(f"kirari/{name}") for name in ("kirari.exe", "kirari_backend_vulkan.dll", "spdlog.dll")}
        with engine.extractfile(members[0]) as stream:
            files[ENGINE_DLL] = stream.read()
        pe = {}
        for name, blob in files.items():
            path = temp / name
            path.write_bytes(blob)
            pe[name] = inspect_pe(tool, path)
        dll = pe[ENGINE_DLL]
        lower = {name.casefold() for name in dll["imports"]}
        require("nvinfer_11.dll" in lower and "spdlog.dll" in lower and "nvinfer_10.dll" not in lower,
                "imports TensorRT/spdlog attendus absents")
        require(set(dll["exports"]) == EXPECTED_EXPORTS, "interface de bibliothèque différente")
        require(not any(name.casefold().startswith("nvinfer") for name in pe["kirari.exe"]["imports"]),
                "le lecteur importe TensorRT avant le chargement du module")

    return {"scope": "CPU, archives publiées, aucune exécution Windows ni GPU", "tag": TAG, "commit": COMMIT,
            "engine_version": VERSION, "archives": raw, "signed_index_sha256": sha(index),
            "embedded_windows_lock_sha256": sha(engine_lock), "onnx_matches_linux": onnx,
            "portable_executables": pe, "locked_vendor_files": len(runtime)}, runtime


def verify_runtime(folders, sm, runtime):
    locked = {entry["name"].casefold(): entry for entry in runtime}
    cuda_files = {"nvinfer_11.dll", "nvinfer_plugin_11.dll", "nvonnxparser_11.dll", "nvrtc64_130_0.dll",
                  "nvrtc-builtins64_135.dll", "nvinfer_builder_resource_ptx_11.dll", "trtexec.exe",
                  f"nvinfer_builder_resource_sm{sm}_11.dll"}
    require(cuda_files <= locked.keys(), f"SM{sm} sans ressource dans l’index signé")
    roots = [folder.resolve(strict=True) for folder in folders]
    present = {}
    for folder in roots:
        for path in folder.iterdir():
            name = path.name.casefold()
            if name in locked:
                row = locked[name]
                verified_file(path, row["size"], row["sha256"])
                present[name] = row["sha256"]
    require(cuda_files <= present.keys(), "fichiers du poste manquants : " + ", ".join(sorted(cuda_files - present.keys())))
    return {"gpu_sm_requested": sm, "vendor_files_on_disk": present, "actual_runtime_load_proven": False}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, default=UP / "rc11-public-recovery-assets")
    p.add_argument("--receipts", type=Path, default=UP)
    p.add_argument("--llvm-readobj", default="llvm-readobj")
    p.add_argument("--vendor-dir", type=Path, action="append", default=[])
    p.add_argument("--sm", type=int)
    args = p.parse_args()
    if bool(args.vendor_dir) != (args.sm is not None):
        p.error("--vendor-dir et --sm s’utilisent ensemble")
    result, runtime = cpu_audit(args.assets, args.receipts, args.llvm_readobj)
    if args.vendor_dir:
        result["vendor_preflight"] = verify_runtime(args.vendor_dir, args.sm, runtime)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
