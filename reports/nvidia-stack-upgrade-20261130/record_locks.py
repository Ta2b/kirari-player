#!/usr/bin/env python3
"""Audit des coordonnées ZIP et RECORD des roues NVIDIA ; transferts bornés, aucun binaire exécuté."""
import base64
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import struct
import urllib.request
import zipfile
import zlib

HERE = Path(__file__).resolve().parent
MAX_RANGE = 8 << 20
TOTAL_BUDGET = 16 << 20
ARCHES = {"sm75", "sm80", "sm86", "sm89", "sm90", "sm100", "sm120"}
WHEELS = {
    "linux": [
        ("tensorrt-cu13-libs", "tensorrt_cu13_libs-11.5.0.63-py3-none-manylinux_2_28_x86_64.whl"),
        ("nvidia-cuda-nvrtc", "nvidia_cuda_nvrtc-13.5.37-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl"),
    ],
    "windows": [
        ("tensorrt-cu13-libs", "tensorrt_cu13_libs-11.5.0.63-py3-none-win_amd64.whl"),
        ("nvidia-cuda-nvrtc", "nvidia_cuda_nvrtc-13.5.37-py3-none-win_amd64.whl"),
    ],
}


class RangeFile(io.RawIOBase):
    def __init__(self, url, stream=False):
        self.url, self.pos, self.transferred, self.calls = url, 0, 0, 0
        self.budget = (6 << 30) if stream else TOTAL_BUDGET
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=30) as response:
            if response.status != 200 or not response.geturl().startswith("https://"):
                raise ValueError("HEAD invalid")
            self.size = int(response.headers["Content-Length"])
        if self.size <= 0:
            raise ValueError("empty archive")

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        base = (0, self.pos, self.size)[whence]
        pos = base + offset
        if not 0 <= pos <= self.size:
            raise ValueError("seek out of bounds")
        self.pos = pos
        return self.pos

    def read(self, length=-1):
        if length < 0:
            length = self.size - self.pos
        length = min(length, self.size - self.pos)
        if not length:
            return b""
        if length < 0 or length > MAX_RANGE or self.transferred + length > self.budget:
            raise ValueError(f"range budget exceeded ({length})")
        first, last = self.pos, self.pos + length - 1
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={first}-{last}"})
        with urllib.request.urlopen(request, timeout=60) as response:
            if response.status != 206 or not response.geturl().startswith("https://"):
                raise ValueError("refused non-206 range before body")
            if response.headers.get("Content-Range") != f"bytes {first}-{last}/{self.size}":
                raise ValueError("bad Content-Range")
            if response.headers.get("Content-Length") != str(length):
                raise ValueError("bad Content-Length")
            data = response.read(length + 1)
        if len(data) != length:
            raise ValueError("range body size mismatch")
        self.pos += length
        self.transferred += length
        self.calls += 1
        return data


def selection(platform, package, name):
    if platform == "linux":
        if package == "tensorrt-cu13-libs":
            if name in {"libnvinfer.so.11", "libnvinfer_plugin.so.11", "libnvonnxparser.so.11"}:
                return ""
            match = re.fullmatch(r"libnvinfer_builder_resource_(ptx|sm\d+)\.so\.\d+\.\d+\.\d+", name)
        else:
            return "" if name in {"libnvrtc.so.13", "libnvrtc-builtins.so.13.5"} else None
    elif package == "tensorrt-cu13-libs":
        if name in {"nvinfer_11.dll", "nvinfer_plugin_11.dll", "nvonnxparser_11.dll"}:
            return ""
        match = re.fullmatch(r"nvinfer_builder_resource_(ptx|sm\d+)_11\.dll", name)
    else:
        return "" if name in {"nvrtc64_130_0.dll", "nvrtc-builtins64_135.dll"} else None
    if match:
        arch = match.group(1)
        if arch == "ptx":
            return ""
        if arch in ARCHES:
            return arch
    return None


def stream_member(source, item, offset):
    """Hash exact bytes, verify ZIP CRC/size, bound compressed and decompressed chunks."""
    h = hashlib.sha256()
    crc = 0
    total = 0
    decoder = zlib.decompressobj(-15) if item.compress_type == zipfile.ZIP_DEFLATED else None

    def consume(data):
        nonlocal crc, total
        h.update(data)
        crc = zlib.crc32(data, crc)
        total += len(data)
        if total > item.file_size:
            raise ValueError("uncompressed size exceeded")

    source.seek(offset)
    left = item.compress_size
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
                raise ValueError("extra compressed bytes")
    if decoder is not None:
        while data := decoder.decompress(b"", 4 << 20):
            consume(data)
        if not decoder.eof or decoder.unused_data:
            raise ValueError("unfinished deflate stream")
    if total != item.file_size or crc != item.CRC:
        raise ValueError("actual member CRC/size mismatch")
    return h.digest()


def wheel_entries(platform, package, name, stream):
    html = (HERE / "index" / (package + ".html")).read_text()
    found = re.findall(f'href="{re.escape(name)}#sha256=([0-9a-f]{{64}})"', html)
    if len(found) != 1:
        raise ValueError(f"wheel SHA unavailable: {name}")
    url = f"https://pypi.nvidia.com/{package}/{name}"
    source = RangeFile(url, stream)
    out, direct, differences = [], [], []
    with zipfile.ZipFile(source) as wheel:
        info = wheel.infolist()
        records = [item for item in info if item.filename.endswith(".dist-info/RECORD")]
        if len(records) != 1 or records[0].file_size > 256 << 10:
            raise ValueError("unexpected wheel RECORD")
        record = wheel.read(records[0])
        rows = {}
        for member, digest, size in csv.reader(io.StringIO(record.decode("utf-8"))):
            if member in rows:
                raise ValueError("duplicate entry in RECORD")
            rows[member] = (digest, size)
        for item in info:
            basename = item.filename.rsplit("/", 1)[-1]
            arch = selection(platform, package, basename)
            if arch is None:
                continue
            algorithm, value = rows[item.filename][0].split("=", 1)
            digest = base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))
            if algorithm != "sha256" or len(digest) != 32:
                raise ValueError(f"invalid member digest/size in wheel RECORD: {item.filename}: {algorithm}, {len(digest)} bytes, RECORD {rows[item.filename][1]}, ZIP {item.file_size}")
            if int(rows[item.filename][1]) != item.file_size and not stream:
                raise ValueError(f"invalid member size in wheel RECORD: {item.filename}: RECORD {rows[item.filename][1]}, ZIP {item.file_size}")
            if item.flag_bits & 1 or item.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                raise ValueError("unsupported member method")
            source.seek(item.header_offset)
            header = source.read(30)
            if header[:4] != b"PK\x03\x04":
                raise ValueError("invalid local ZIP header")
            method = struct.unpack_from("<H", header, 8)[0]
            nlen, elen = struct.unpack_from("<HH", header, 26)
            if method != item.compress_type or source.read(nlen).decode("utf-8") != item.filename:
                raise ValueError("local ZIP header mismatch")
            offset = item.header_offset + 30 + nlen + elen
            if offset + item.compress_size > source.size:
                raise ValueError("member out of archive bounds")
            if stream:
                print(f"STREAM {platform} {basename}: {item.compress_size} packed bytes", flush=True)
                real = stream_member(source, item, offset)
                if real != digest or int(rows[item.filename][1]) != item.file_size:
                    differences.append(dict(name=basename, record_size=int(rows[item.filename][1]), actual_size=item.file_size,
                                            record_sha256=digest.hex(), actual_sha256=real.hex()))
                digest = real
                direct.append(basename)
                print(f"HASH {basename} {digest.hex()}", flush=True)
            elif item.compress_size <= 2 << 20 and item.file_size <= 8 << 20:
                data = wheel.read(item)
                if hashlib.sha256(data).digest() != digest:
                    raise ValueError("direct member SHA differs from RECORD")
                direct.append(basename)
            result = dict(id="tensorrt", platform=platform, url=url, name=basename,
                          data_offset=offset, packed_size=item.compress_size, size=item.file_size,
                          method="stored" if item.compress_type == zipfile.ZIP_STORED else "deflate",
                          sha256=digest.hex())
            if arch:
                result["arch"] = arch
            out.append(result)
    metadata = dict(url=url, declared_wheel_sha256=found[0], archive_size=source.size,
                    record_sha256=hashlib.sha256(record).hexdigest(), metadata_bytes=source.transferred,
                    range_calls=source.calls, directly_verified=direct, record_differences=differences,
                    member_names=[e["name"] for e in out])
    return out, metadata


BUILDERS = {
    "linux": dict(id="tensorrt", platform="linux", url="https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/libnvinfer-bin_11.5.0.63-1+cuda13.5_amd64.deb",
                  name="trtexec", data_offset=0, packed_size=903518, size=2747640, method="deb-trtexec",
                  sha256="af9ed937b357eef04f7ce050f2a89cb8689ff407dc820ccb8653c5192b8ebb85",
                  archive_sha256="6f29eaff8bfc658dd917c31701f09991e5fed6593781c32a9c5cbeb07a5289de"),
    "windows": dict(id="tensorrt", platform="windows", url="https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/11.5.0/zip/TensorRT-Enterprise-11.5.0.63-Windows-amd64-cuda-13.5-Release-external.zip",
                    name="trtexec.exe", data_offset=277928189, packed_size=458969, size=1005680,
                    method="deflate", sha256="1cedc1738d4af0f3b4a5b517d019476a89a5b37ded0a725f6304395f8df4433f"),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--platform", choices=WHEELS, required=False)
    args = parser.parse_args()
    audit = {}
    for platform, wheels in WHEELS.items():
        if args.platform and args.platform != platform:
            continue
        entries = [BUILDERS[platform]]
        audit[platform] = []
        for package, name in wheels:
            new, metadata = wheel_entries(platform, package, name, args.stream)
            entries += new
            audit[platform].append(metadata)
            print(platform, package, len(new), metadata["metadata_bytes"], "direct", metadata["directly_verified"], flush=True)
            print(metadata["member_names"], flush=True)
        names = [e["name"] for e in entries]
        if len(entries) != 14 or len(names) != len(set(names)) or {e.get("arch", "") for e in entries} != ARCHES | {""}:
            raise ValueError(f"incomplete production inventory {platform}: {names}")
        lines = ["# CANDIDAT TRT 11.5.0.63 / NVRTC 13.5.37, NON QUALIFIÉ POUR PUBLICATION.",
                 "# SHA de chaque membre recalculé par plages, CRC/tailles vérifiés." if args.stream else
                 "# SHA des gros membres : RECORD officiel (pas re-hachés indépendamment).", ""]
        for entry in entries:
            lines.append("[[vendor_file]]")
            lines += [f"{key} = {json.dumps(value)}" for key, value in entry.items()]
            lines.append("")
        filename = f"tensorrt-{platform}-x64.{'verified' if args.stream else 'candidate'}.lock"
        (HERE / filename).write_text("\n".join(lines))
        (HERE / f"record-audit-{platform}.json").write_text(json.dumps(audit[platform], indent=2) + "\n")


if __name__ == "__main__":
    main()
