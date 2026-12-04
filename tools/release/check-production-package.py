#!/usr/bin/env python3
"""Vérifie le contenu distribué, sans lancer le lecteur ni extraire les archives."""
import argparse
from pathlib import Path, PurePosixPath
import stat
import sys
import tarfile
import zipfile


HERE = Path(__file__).resolve().parent
MODEL_SUFFIXES = (".onnx", ".onnx.data", ".engine", ".plan", ".pkl", ".pth", ".pt", ".safetensors", ".tflite")


def manifest():
    return {"models/" + line for line in (HERE / "models-production.txt").read_text().splitlines()
            if line and not line.startswith("#")}


def kind(path):
    return "link" if path.is_symlink() else "directory" if path.is_dir() else "file" if path.is_file() else "special"


def stage_entries(root):
    if not root.is_dir():
        raise ValueError(f"dossier de paquet absent : {root}")
    for path in root.rglob("*"):
        yield path.relative_to(root).as_posix(), kind(path)


def archive_entries(archive, platform):
    top = "kirari-linux-x64" if platform == "linux" else "kirari"

    def relative(name):
        if platform == "windows":
            name = name.replace("\\", "/")
        name = name.removeprefix("./").rstrip("/")
        if name == top:
            return ""
        if not name.startswith(top + "/"):
            raise ValueError(f"entrée hors du dossier du lecteur : {name}")
        return name[len(top) + 1:]

    if platform == "linux":
        with tarfile.open(archive, "r|gz") as tar:
            for item in tar:
                yield relative(item.name), "file" if item.isfile() else "directory" if item.isdir() else "link"
    else:
        with zipfile.ZipFile(archive) as zip_file:
            for item in zip_file.infolist():
                mode = item.external_attr >> 16
                regular = stat.S_IFMT(mode) in (0, stat.S_IFREG)
                yield relative(item.filename), "directory" if item.is_dir() else "file" if regular else "link"


def check(entries, platform, without_models, without_cuda=False):
    required = set() if without_models else manifest()
    shared_dlls = {"spdlog.dll"} if platform == "windows" else set()
    model_dirs = {parent.as_posix() for name in required for parent in PurePosixPath(name).parents if parent.name}
    suffix = "so" if platform == "linux" else "dll"
    # Vulkan partout, et le module CUDA natif livré dans l'archive (ADR 0018 §2) : il ne lie que cudart en
    # statique et libcuda du pilote, aucun fichier de NVIDIA.
    modules = {"kirari_backend_vulkan." + suffix, "kirari_backend_tensorrt." + suffix}
    wanted_modules = {"kirari_backend_vulkan." + suffix} if without_cuda else modules
    seen = set()
    actual = set()
    for name, entry_kind in entries:
        if not name and entry_kind == "directory":
            continue
        path = PurePosixPath(name)
        if not name or str(path) != name or path.is_absolute() or ".." in path.parts:
            raise ValueError(f"chemin de paquet inattendu : {name}")
        key = name.casefold() if platform == "windows" else name
        if key in seen:
            raise ValueError(f"entrée de paquet dupliquée : {name}")
        seen.add(key)

        if key in shared_dlls:
            if entry_kind != "file":
                raise ValueError(f"DLL commune non régulière : {name}")
            actual.add(key)
            continue

        if path.parts[0].casefold() == "models":
            if entry_kind == "directory" and name in model_dirs:
                continue
            if entry_kind != "file" or name not in required:
                raise ValueError(f"modèle ou fichier non autorisé : {name}")
            actual.add(name)
            continue
        basename = path.name.casefold()
        if any(part.casefold() in ("zml", "triton", "slang") for part in path.parts) or basename.startswith(
                ("libzml_", "zml_", "libtriton", "triton_", "libslang", "slang-", "slang_", "libonnxruntime", "onnxruntime")):
            raise ValueError(f"runtime de recherche non autorisé : {name}")
        if basename.startswith(("kirari_backend_", "ajp_backend_")):
            if name not in modules or entry_kind != "file":
                raise ValueError(f"backend non autorisé : {name}")
            actual.add(name)
        elif basename.endswith(MODEL_SUFFIXES) or basename in ("trtexec", "trtexec.exe") or basename.startswith(
                ("libnvinfer", "nvinfer_", "nvinfer_builder", "nvinfer_plugin", "libnvonnxparser", "nvonnxparser_",
                 "libnvrtc", "nvrtc64_", "nvrtc-builtins", "libcuda", "cudart64_", "nvcuda", "libnvidia-", "nvml",
                 "libcublas", "cublas", "libnvjitlink", "nvjitlink", "libnvptxcompiler", "nvptxcompiler",
                 "libnvfatbin", "nvfatbin", "libcufft", "cufft", "libcurand", "curand", "libcusolver", "cusolver",
                 "libcusparse", "cusparse")):
            raise ValueError(f"fichier hors du périmètre du lecteur : {name}")
    missing = (required | wanted_modules | shared_dlls) - actual
    if missing:
        raise ValueError("fichiers de production manquants : " + ", ".join(sorted(missing)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--stage", type=Path)
    choice.add_argument("--archive", type=Path)
    parser.add_argument("platform", choices=("linux", "windows"))
    parser.add_argument("--without-models", action="store_true", help="paquet local/CI sans modèles, jamais public")
    parser.add_argument("--without-cuda", action="store_true", help="paquet local/CI sans module CUDA, jamais public")
    args = parser.parse_args()
    try:
        entries = stage_entries(args.stage) if args.stage else archive_entries(args.archive, args.platform)
        check(entries, args.platform, args.without_models, args.without_cuda)
    except (OSError, ValueError, tarfile.TarError, zipfile.BadZipFile) as error:
        print(error, file=sys.stderr)
        return 1
    print(f"{args.stage or args.archive} : inventaire de production conforme")
    return 0


if __name__ == "__main__":
    sys.exit(main())
