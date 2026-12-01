"""Inspecte les en-têtes ELF des roues officielles PyPI par plages HTTP, sans code exécutable."""
import argparse
import io
import json
import struct
import urllib.request
import zipfile


class RemoteZip(io.RawIOBase):
    def __init__(self, url, size, budget=2 * 1024 * 1024):
        if not url.startswith(("https://files.pythonhosted.org/",
                               "https://github.com/alibaba/MNN/releases/download/")) or size <= 0:
            raise ValueError("seules les archives MNN officielles sont prévues")
        self.url, self.size, self.budget, self.pos, self.received = url, size, budget, 0, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        base = {0: 0, 1: self.pos, 2: self.size}[whence]
        new = base + offset
        if not 0 <= new <= self.size:
            raise ValueError("seek hors archive")
        self.pos = new
        return new

    def read(self, n=-1):
        n = self.size - self.pos if n < 0 else min(n, self.size - self.pos)
        if n == 0:
            return b""
        if self.received + n > self.budget:
            raise ValueError("budget réseau des métadonnées dépassé")
        begin, end = self.pos, self.pos + n - 1
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={begin}-{end}",
                                                           "Accept-Encoding": "identity"})
        with urllib.request.urlopen(request, timeout=15) as response:
            if response.status != 206 or response.headers.get("Content-Range") != f"bytes {begin}-{end}/{self.size}":
                raise ValueError("le serveur n'a pas respecté la plage")
            data = response.read(n + 1)
        if len(data) != n:
            raise ValueError("réponse HTTP tronquée ou trop longue")
        self.received += n
        self.pos += n
        return data


def gnu_stack(data):
    if len(data) < 64 or data[:6] != b"\x7fELF\x02\x01":
        raise ValueError("ELF64 little-endian non reconnu")
    fields = struct.unpack("<16sHHIQQQIHHHHHH", data[:64])
    offset, stride, count = fields[5], fields[9], fields[10]
    if stride != 56 or offset + stride * count > len(data):
        raise ValueError("table des program headers hors préfixe")
    flags = []
    for i in range(count):
        typ, flag = struct.unpack_from("<II", data, offset + i * stride)
        if typ == 0x6474E551:  # PT_GNU_STACK
            flags.append(flag)
    if len(flags) != 1:
        return {"status": "unknown_stack"}
    flag = flags[0]
    return {"status": "stack_executable" if flag & 1 else "stack_non_executable",
            "p_flags": flag}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("url")
    cli.add_argument("size", type=int)
    cli.add_argument("--cpp", action="store_true", help="archive C++ release MNN")
    args = cli.parse_args()
    file = RemoteZip(args.url, args.size)
    result = {}
    with zipfile.ZipFile(file) as archive:
        for name in archive.namelist():
            base = name.rsplit("/", 1)[-1]
            wanted = (name.endswith(".so") and ("_mnncengine" in name or "_tools" in name))
            if args.cpp:
                wanted = (base in {"MNNConvert", "libMNN.so", "libMNN_Express.so", "libMNNConvertDeps.so"}
                          or base.startswith("libMNN.so.")
                          or base.startswith("libMNNConvertDeps.so."))
            if wanted:
                with archive.open(name) as stream:
                    data = stream.read(4096)
                    try:
                        result[name] = gnu_stack(data)
                    except ValueError:
                        result[name] = {"status": "not_elf_link_or_unknown", "prefix_bytes": len(data)}
                    result[name]["compressed_bytes"] = archive.getinfo(name).compress_size
                    result[name]["uncompressed_bytes"] = archive.getinfo(name).file_size
    print(json.dumps({"url": args.url, "size": args.size, "downloaded_header_bytes": file.received,
                      "extensions": result, "full_archive_sha_not_verified": True}, indent=2))
