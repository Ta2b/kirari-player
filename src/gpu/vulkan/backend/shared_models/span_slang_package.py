"""Installe le paquet Slang scalaire authentifié de SPAN Balanced pour le backend Vulkan."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

MANIFEST_SHA = "b6ae3a9a3c47273fbe037517451c8fdcb0c443cfa750a834773400fb9e92df20"
SHADERS = ("stem", "relu", "gate", "gate-cat", "pixel")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_checked(path, expected):
    data = path.read_bytes()
    if sha(data) != expected:
        raise ValueError(f"Empreinte différente pour {path}")
    return data


def pack(root):
    manifest = json.loads(read_checked(root / "manifest.json", MANIFEST_SHA))
    read_checked(root / "captured" / "graph.txt", manifest["profiles"]["captured"]["plan_sha256"])
    shaders = [read_checked(root / "shaders" / f"{name}.spv", manifest["shaders"][name])
               for name in SHADERS]
    weights = [read_checked(root / "weights" / name, digest)
               for name, digest in sorted(manifest["weights"].items())]
    return b"KIRARISPAN1\0" + b"".join(shaders + weights)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scalar_package", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    payload = pack(args.scalar_package)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.output.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(payload)
            stream.flush()
            stream.close()
            temp.replace(args.output)
        finally:
            temp.unlink(missing_ok=True)
    print(f"{sha(payload)}  {args.output}")


if __name__ == "__main__":
    main()
