"""Prepare an isolated runtime using only locally available, rehashed lock members (Ada/Linux)."""
import argparse
import hashlib
import json
from pathlib import Path
import tomllib


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = Path("/home/ta2b/Documents/Ultimate-Anime-VideoPlayer/build/chantier-nvidia").resolve()
    out = args.out.resolve()
    if not out.is_relative_to(root) or out.exists():
        raise ValueError("private new qualification directory required")
    files = tomllib.loads(args.lock.read_text())["vendor_file"]
    selected = [f for f in files if f.get("arch", "") in ("", "sm89")]
    assert len(selected) == 8 and len({f["name"] for f in selected}) == len(selected)
    stage = out / "runtime"
    stage.mkdir(parents=True)
    installed = Path("/home/ta2b/.local/share/kirari/backends/tensorrt/11.3.0.99")
    sdk = Path("/home/ta2b/ajp-sdk/tensorrt/lib")
    raw = Path("/tmp/kirari-trtexec-deb-audit.ZKmJLR/usr/bin/trtexec")
    report = {"lock_sha256": digest(args.lock), "arch": "sm89", "files": []}
    for entry in selected:
        name = entry["name"]
        assert Path(name).name == name
        candidates = (raw,) if name == "trtexec" else (installed / name, sdk / name)
        for path in candidates:
            if path.is_file() and path.stat().st_size == entry["size"] and digest(path) == entry["sha256"]:
                source = path.resolve()
                (stage / name).symlink_to(source)
                report["files"].append({"name": name, "size": entry["size"], "sha256": entry["sha256"],
                                        "source": str(source), "vendor_url": entry["url"]})
                break
        else:
            raise RuntimeError(f"no exact local copy: {name}")
        assert digest(stage / name) == entry["sha256"]
    (out / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{len(report['files'])} lock members verified; only private symlinks, rehash before any test")


if __name__ == "__main__":
    main()
