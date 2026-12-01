"""Libère uniquement les bibliothèques de notre scratch absentes du cargo tree Vulkan généré."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import tomllib


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scratch", type=Path)
    p.add_argument("--apply", action="store_true")
    p.add_argument("--include-inactive-sources", action="store_true",
                   help="libère aussi les sources crates inactives, archives .crate conservées")
    args = p.parse_args()
    scratch = args.scratch.resolve()
    if scratch.parent != Path("/dev/shm") or not scratch.name.startswith("kirari-burn-"):
        raise ValueError("Scratch dédié attendu")
    active_path = scratch / "vulkan-generated-active.txt"
    active = set(active_path.read_text().splitlines())
    if not {"burn", "burn-store", "cubecl", "wgpu"} <= active or {"burn-flex", "burn-onnx", "onnx-ir"} & active:
        raise ValueError("Le cargo tree ne correspond pas au runner Vulkan généré")
    target = scratch / "target" / "debug"
    candidates = []
    pattern = re.compile(r"lib([A-Za-z0-9_]+)-([0-9a-f]{16})\.(rlib|rmeta|so)")
    for path in sorted((target / "deps").iterdir()):
        match = pattern.fullmatch(path.name)
        if not match or not path.is_file() or path.is_symlink():
            continue
        crate, digest, _ = match.groups()
        fps = [x for x in (target / ".fingerprint").glob(f"*-{digest}")
               if (x / f"lib-{crate}.json").is_file()]
        if len(fps) != 1:
            continue
        package = fps[0].name[:-(len(digest) + 1)]
        if package not in active:
            candidates.append({"path": str(path.relative_to(scratch)), "bytes": path.stat().st_size,
                               "package": package, "kind": "library"})
    registry = scratch / "cargo" / "registry" / "src"
    if args.include_inactive_sources:
        for path in sorted(registry.glob("*/*")):
            manifest = path / "Cargo.toml"
            if not path.is_dir() or path.is_symlink() or not manifest.is_file():
                continue
            package = tomllib.loads(manifest.read_text()).get("package", {}).get("name")
            if not package or package in active:
                continue
            if not any((scratch / "cargo" / "registry" / "cache").glob(f"*/{path.name}.crate")):
                continue  # conserver toute source qui ne dispose pas d'une archive réextractible
            bytes_ = sum(f.stat().st_size for f in path.rglob("*") if f.is_file() and not f.is_symlink())
            candidates.append({"path": str(path.relative_to(scratch)), "bytes": bytes_,
                               "package": package, "kind": "inactive-source"})
    report = {"scratch": str(scratch), "active_tree_sha256": hashlib.sha256(active_path.read_bytes()).hexdigest(),
              "reclaimable_bytes": sum(x["bytes"] for x in candidates), "files": candidates,
              "applied": args.apply}
    if args.apply:
        for record in candidates:
            path = scratch / record["path"]
            if record["kind"] == "library":
                if path.resolve().parent != target / "deps" or path.stat().st_size != record["bytes"]:
                    raise ValueError("Le fichier à libérer a changé")
                path.unlink()
            else:
                if path.resolve().parent.parent != registry or path.is_symlink():
                    raise ValueError("La source à libérer n'est pas dans notre registre dédié")
                shutil.rmtree(path)
    print(json.dumps(report, indent=2) + "\n", end="")


if __name__ == "__main__":
    main()
