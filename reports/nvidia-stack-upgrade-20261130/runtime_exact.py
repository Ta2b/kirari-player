#!/usr/bin/env python3
"""Installe uniquement les membres Linux Ada déjà épinglés, sans archive intermédiaire."""
import hashlib
import os
from pathlib import Path
import shutil
import sys
import tempfile
import tomllib
import zlib

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from record_locks import MAX_RANGE, RangeFile

PARENT = Path("/home/ta2b/Documents/Ultimate-Anime-VideoPlayer/build/chantier-nvidia/upgrade-11.5-20261130")
DEST = PARENT / "runtime-exact"
RESERVE = int(3.5 * (1 << 30))
LINKS = {
    "libnvrtc-builtins.so.13.5": Path("/opt/cuda/lib64/libnvrtc-builtins.so.13.5"),
    "trtexec": Path("/home/ta2b/Documents/Ultimate-Anime-VideoPlayer/build/chantier-nvidia/trt-11.5-candidat/raw-deb/trtexec"),
}
NAMES = {"libnvinfer.so.11", "libnvinfer_plugin.so.11", "libnvonnxparser.so.11", "libnvinfer_builder_resource_ptx.so.11.5.0",
         "libnvinfer_builder_resource_sm89.so.11.5.0", "libnvrtc.so.13"}


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while data := stream.read(4 << 20):
            h.update(data)
    return h.hexdigest()


def check_file(path, entry):
    if path.stat().st_size != entry["size"] or sha(path) != entry["sha256"]:
        raise ValueError(f"file size/SHA mismatch: {path}")


def extract(source, entry, path, remaining):
    decoder = zlib.decompressobj(-15) if entry["method"] == "deflate" else None
    if entry["method"] not in ("deflate", "stored"):
        raise ValueError("unsupported archive method")
    h = hashlib.sha256()
    total = 0
    source.seek(entry["data_offset"])
    left = entry["packed_size"]
    with path.open("xb") as output:
        def consume(data):
            nonlocal total, remaining
            if len(data) > remaining or total + len(data) > entry["size"]:
                raise ValueError("uncompressed size exceeded")
            if shutil.disk_usage(PARENT).free < RESERVE + remaining:
                raise OSError("disk reserve would be exceeded")
            output.write(data)
            h.update(data)
            total += len(data)
            remaining -= len(data)

        while left:
            chunk = source.read(min(MAX_RANGE, left))
            left -= len(chunk)
            if decoder is None:
                consume(chunk)
            else:
                while chunk:
                    consume(decoder.decompress(chunk, 4 << 20))
                    chunk = decoder.unconsumed_tail
                if decoder.unused_data:
                    raise ValueError("unexpected compressed bytes")
        if decoder is not None:
            while data := decoder.decompress(b"", 4 << 20):
                consume(data)
            if not decoder.eof or decoder.unused_data:
                raise ValueError("incomplete deflate stream")
        if total != entry["size"] or h.hexdigest() != entry["sha256"]:
            raise ValueError("downloaded member size/SHA mismatch")
        output.flush()
        os.fsync(output.fileno())


def main():
    if DEST.exists() or DEST.is_symlink() or not PARENT.is_dir():
        raise ValueError("runtime destination already exists or parent missing")
    files = tomllib.loads((HERE / "tensorrt-linux-x64.verified.lock").read_text())["vendor_file"]
    by = {e["name"]: e for e in files}
    selected = [e for e in files if e["name"] in NAMES]
    if {e["name"] for e in selected} != NAMES:
        raise ValueError("missing desired runtime entries")
    for name, path in LINKS.items():
        check_file(path, by[name])
    if not os.access(LINKS["trtexec"], os.X_OK):
        raise ValueError("raw constructor is not executable")
    remaining = sum(e["size"] for e in selected)
    print(f"space before {shutil.disk_usage(PARENT).free}, expected {remaining}, reserve {RESERVE}", flush=True)
    if shutil.disk_usage(PARENT).free < RESERVE + remaining:
        raise OSError("not enough disk space")
    stage = Path(tempfile.mkdtemp(prefix=".runtime-exact-", dir=PARENT))
    sources = {}
    try:
        for entry in selected:
            url = entry["url"]
            if url not in sources:
                sources[url] = RangeFile(url, stream=True)
            path = stage / entry["name"]
            print(f"download {path.name} ({entry['packed_size']} -> {entry['size']})", flush=True)
            extract(sources[url], entry, path, remaining)
            remaining -= entry["size"]
            print(f"verified {path.name} {entry['sha256']}, space {shutil.disk_usage(PARENT).free}", flush=True)
        for name, path in LINKS.items():
            (stage / name).symlink_to(path.resolve())
        for name in sorted(NAMES | LINKS.keys()):
            check_file(stage / name, by[name])
            print(f"{by[name]['sha256']}  {name}", flush=True)
        if shutil.disk_usage(PARENT).free < RESERVE or DEST.exists() or DEST.is_symlink():
            raise OSError("unsafe final runtime publication")
        stage.rename(DEST)
        print(f"runtime exact {DEST}, space {shutil.disk_usage(PARENT).free}", flush=True)
    except BaseException:
        # Le seul dossier créé ici, jamais un SDK ou une installation précédente.
        shutil.rmtree(stage)
        raise


if __name__ == "__main__":
    main()
