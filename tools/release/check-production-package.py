#!/usr/bin/env python3
"""Checks the distributed content, without starting the player or extracting the archives."""
import argparse
from pathlib import Path, PurePosixPath
import re
import stat
import sys
import tarfile
import zipfile


HERE = Path(__file__).resolve().parent
MODEL_SUFFIXES = (".onnx", ".onnx.data", ".engine", ".plan", ".pkl", ".pth", ".pt", ".safetensors", ".tflite")
# NVIDIA's libraries, by name prefix (lower case): none ships, the CUDA module links cudart statically and the
# driver's libcuda / nvcuda at run time.
NVIDIA_PREFIXES = (
    "libnvinfer", "nvinfer_", "nvinfer_builder", "nvinfer_plugin", "libnvonnxparser", "nvonnxparser_",
    "libnvrtc", "nvrtc64_", "nvrtc-builtins", "libcuda", "cudart64_", "nvcuda", "libnvidia-", "nvml",
    "libcublas", "cublas", "libnvjitlink", "nvjitlink", "libnvptxcompiler", "nvptxcompiler",
    "libnvfatbin", "nvfatbin", "libcufft", "cufft", "libcurand", "curand", "libcusolver", "cusolver",
    "libcusparse", "cusparse", "libcudnn", "cudnn", "libcupti", "cupti", "libnpp", "npp", "libnvtoolsext",
    "nvtoolsext", "libnvtx", "nvtx", "libnvvm", "nvvm", "libnccl", "nccl", "libnvdisasm", "nvdisasm",
    "libnvjpeg", "nvjpeg", "libnvblas", "nvblas", "libcutensor", "cutensor", "libnvcomp", "nvcomp",
    # The video and display libraries of the driver: decoding, encoding, optical flow, NVAPI.
    "libnvcuvid", "nvcuvid", "nvencodeapi", "libnvidia-encode", "nvofapi", "libnvidia-opticalflow", "nvapi")
# The player's own files, without which the package does not work: the executable, the HDR grade's LUTs, the
# package kind the updater reads (kirari-package.txt), the file list it removes by (kirari-files.txt), the
# licences; under Linux, the bundled libraries and the last-resort Japanese font too. A folder counts when it
# holds at least one file.
PLAYER_FILES = {
    "linux": {"kirari", "kirari-package.txt", "kirari-files.txt", "LICENSE", "THIRD_PARTY_NOTICES.md"},
    "windows": {"kirari.exe", "kirari-package.txt", "kirari-files.txt", "LICENSE", "THIRD_PARTY_NOTICES.md"},
}
PLAYER_DIRS = {"linux": {"luts", "lib", "fonts", "licenses"}, "windows": {"luts", "licenses"}}
# The licence texts the shipped libraries require beside them (LGPL, copyright notices), by component:
# licenses/<name>/… under Linux (linux-from-source.sh), licenses/<port>.txt under Windows (vcpkg's copyright).
# The icons of the interface themes are embedded; their texts are in licenses/theme-icons.txt on both.
REQUIRED_LICENCES = {"ffmpeg", "libplacebo", "libass", "sdl3", "theme-icons"}
# The encoders an export tries first on an NVIDIA card (src/export/encoder_choice.cpp), by the name FFmpeg
# registers in libavcodec. A build whose configure was not asked for NVENC lacks them without an error, and the
# export then falls back to another encoder without its settings.
REQUIRED_ENCODERS = ("hevc_nvenc", "av1_nvenc", "h264_nvenc")
LIBAVCODEC = {"linux": re.compile(r"lib/libavcodec\.so\.\d+"), "windows": re.compile(r"avcodec-\d+\.dll")}


class Contents:
    """What the checks read from a package, picked up while its entries are listed."""

    def __init__(self, platform):
        self.platform = platform
        self.file_list = None
        self.encoders = None  # the required encoders found in libavcodec; None: no libavcodec

    def take(self, name, read):
        if name == "kirari-files.txt":
            self.file_list = read().decode("utf-8")
        elif LIBAVCODEC[self.platform].fullmatch(name):
            library = read()
            self.encoders = {encoder for encoder in REQUIRED_ENCODERS if encoder.encode() + b"\0" in library}


def manifest():
    return {"models/" + line for line in (HERE / "models-production.txt").read_text().splitlines()
            if line and not line.startswith("#")}


def kind(path):
    return "link" if path.is_symlink() else "directory" if path.is_dir() else "file" if path.is_file() else "special"


def stage_entries(root, contents):
    if not root.is_dir():
        raise ValueError(f"package folder missing: {root}")
    for path in root.rglob("*"):
        name = path.relative_to(root).as_posix()
        if path.is_file():
            contents.take(name, path.read_bytes)
        yield name, kind(path)


def archive_entries(archive, platform, contents):
    top = "kirari-linux-x64" if platform == "linux" else "kirari"

    def relative(name):
        if platform == "windows":
            name = name.replace("\\", "/")
        name = name.removeprefix("./").rstrip("/")
        if name == top:
            return ""
        if not name.startswith(top + "/"):
            raise ValueError(f"entry outside the player folder: {name}")
        return name[len(top) + 1:]

    if platform == "linux":
        with tarfile.open(archive, "r|gz") as tar:
            for item in tar:
                name = relative(item.name)
                if item.isfile():
                    contents.take(name, lambda: tar.extractfile(item).read())
                yield name, "file" if item.isfile() else "directory" if item.isdir() else "link"
    else:
        with zipfile.ZipFile(archive) as zip_file:
            for item in zip_file.infolist():
                mode = item.external_attr >> 16
                regular = stat.S_IFMT(mode) in (0, stat.S_IFREG)
                name = relative(item.filename)
                if regular and not item.is_dir():
                    contents.take(name, lambda: zip_file.read(item))
                yield name, "directory" if item.is_dir() else "file" if regular else "link"


def check(entries, platform, without_models, without_cuda=False):
    required = set() if without_models else manifest()
    shared_dlls = {"spdlog.dll"} if platform == "windows" else set()
    model_dirs = {parent.as_posix() for name in required for parent in PurePosixPath(name).parents if parent.name}
    suffix = "so" if platform == "linux" else "dll"
    # Vulkan everywhere, and the native CUDA module shipped in the archive: it only links cudart statically
    # and the driver's libcuda, no NVIDIA file.
    modules = {"kirari_backend_vulkan." + suffix, "kirari_backend_cuda." + suffix}
    wanted_modules = {"kirari_backend_vulkan." + suffix} if without_cuda else modules
    seen = set()
    actual = set()
    for name, entry_kind in entries:
        if not name and entry_kind == "directory":
            continue
        path = PurePosixPath(name)
        if not name or str(path) != name or path.is_absolute() or ".." in path.parts:
            raise ValueError(f"unexpected package path: {name}")
        key = name.casefold() if platform == "windows" else name
        if key in seen:
            raise ValueError(f"duplicate package entry: {name}")
        seen.add(key)

        if key in shared_dlls:
            if entry_kind != "file":
                raise ValueError(f"shared DLL is not a regular file: {name}")
            actual.add(key)
            continue

        if path.parts[0].casefold() == "models":
            if entry_kind == "directory" and name in model_dirs:
                continue
            if entry_kind != "file" or name not in required:
                raise ValueError(f"model or file not allowed: {name}")
            actual.add(name)
            continue
        basename = path.name.casefold()
        if any(part.casefold() in ("zml", "triton", "slang") for part in path.parts) or basename.startswith(
                ("libzml_", "zml_", "libtriton", "triton_", "libslang", "slang-", "slang_", "libonnxruntime", "onnxruntime")):
            raise ValueError(f"research runtime not allowed: {name}")
        if basename.startswith(("kirari_backend_", "ajp_backend_")):
            if name not in modules or entry_kind != "file":
                raise ValueError(f"backend not allowed: {name}")
            actual.add(name)
        elif basename.endswith(MODEL_SUFFIXES) or basename in ("trtexec", "trtexec.exe") or basename.startswith(
                NVIDIA_PREFIXES):
            raise ValueError(f"file outside the player's scope: {name}")
        if entry_kind == "file":
            fold = str.casefold if platform == "windows" else str
            actual |= {f for f in PLAYER_FILES[platform] if fold(f) == key}
            actual |= {d + "/" for d in PLAYER_DIRS[platform] if len(path.parts) > 1 and fold(d) == fold(path.parts[0])}
            if len(path.parts) > 1 and path.parts[0].casefold() == "licenses":
                actual.add("licenses/" + path.parts[1].split(".")[0].casefold())
    wanted_player = PLAYER_FILES[platform] | {d + "/" for d in PLAYER_DIRS[platform]}
    wanted_player |= {"licenses/" + name for name in REQUIRED_LICENCES}
    missing = (required | wanted_modules | shared_dlls | wanted_player) - actual
    if missing:
        raise ValueError("missing production files: " + ", ".join(sorted(missing)))


def check_file_list(listed, files, platform):
    """kirari-files.txt names exactly the package's files (itself apart): the updater removes what a newer
    package no longer lists, and the setup's uninstaller what an update added. An installed folder also holds
    Inno Setup's uninstaller (unins000.exe, .dat), which no list names."""
    fold = str.casefold if platform == "windows" else str
    present = {fold(name): name for name in files if name != "kirari-files.txt"}
    if platform == "windows":
        present = {key: name for key, name in present.items() if not re.fullmatch(r"unins\d+\.(exe|dat|msg)", key)}
    named = {fold(line): line for line in listed.splitlines() if line}
    if missed := sorted(present[key] for key in present.keys() - named.keys()):
        raise ValueError("kirari-files.txt misses: " + ", ".join(missed))
    if absent := sorted(named[key] for key in named.keys() - present.keys()):
        raise ValueError("kirari-files.txt names absent files: " + ", ".join(absent))


def check_encoders(found):
    if found is None:
        raise ValueError("libavcodec missing from the package")
    if missing := [name for name in REQUIRED_ENCODERS if name not in found]:
        raise ValueError("libavcodec built without " + ", ".join(missing))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--stage", type=Path)
    choice.add_argument("--archive", type=Path)
    parser.add_argument("platform", choices=("linux", "windows"))
    parser.add_argument("--without-models", action="store_true", help="local/CI package without models, never public")
    parser.add_argument("--without-cuda", action="store_true", help="local/CI package without the CUDA module, never public")
    args = parser.parse_args()
    try:
        contents = Contents(args.platform)
        entries = list(stage_entries(args.stage, contents) if args.stage else
                       archive_entries(args.archive, args.platform, contents))
        check(entries, args.platform, args.without_models, args.without_cuda)
        check_encoders(contents.encoders)
        check_file_list(contents.file_list or "", [name for name, entry_kind in entries if entry_kind in ("file", "link")],
                        args.platform)
    except (OSError, ValueError, tarfile.TarError, zipfile.BadZipFile) as error:
        print(error, file=sys.stderr)
        return 1
    print(f"{args.stage or args.archive}: production inventory conforms")
    return 0


if __name__ == "__main__":
    sys.exit(main())
