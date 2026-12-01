#!/usr/bin/env python3
"""Installe les ressources qualifiées du fournisseur Vulkan Slang/ncnn."""

import argparse
import hashlib
import re
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROVIDER = ROOT / "src/gpu/vulkan/backend/shared_models"
sys.path.insert(0, str(PROVIDER))
from span_slang_package import pack


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def rife_manifest():
    original, compact = {}, {}
    pattern = re.compile(r'KIRARI_RIFE_ASSET\("([a-zA-Z0-9._/-]+)", "([a-f0-9]{64})"'
                         r'(?:, "([a-f0-9]{64})")?\)')
    for row in (PROVIDER / "rife_ncnn_assets.inc").read_text().splitlines():
        if not row.strip() or row.lstrip().startswith("//"):
            continue
        match = pattern.fullmatch(row.strip())
        if match is None:
            raise ValueError(f"Manifeste RIFE invalide : {row}")
        name, digest, compact_digest = match.groups()
        rel = Path(name)
        if rel.is_absolute() or ".." in rel.parts or rel in original:
            raise ValueError(f"Chemin RIFE invalide : {name}")
        original[rel] = digest
        compact[rel] = compact_digest or digest
    if not original or original == compact:
        raise ValueError("Variantes RIFE absentes ou identiques")
    return {"rife-425-loop": compact, "rife-425": original}


def stage_rife(dest, models, shaders):
    variants = rife_manifest()
    staged = {}
    for rel in next(iter(variants.values())):
        source = (shaders / rel.name if rel.parts[0] == "shaders" else models / rel)
        path = dest / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, path)
        staged[rel] = sha(path)
        if all(staged[rel] != manifest[rel] for manifest in variants.values()):
            raise ValueError(f"Ressource RIFE différente : {source}")
    for name, manifest in variants.items():
        if staged == manifest:
            dest.rename(dest.with_name(name))
            return name, manifest
    raise ValueError("Ressources RIFE issues de variantes incompatibles")


def exact(dest, manifest):
    return (dest.is_dir() and not dest.is_symlink() and
            all((dest / rel).is_file() and not (dest / rel).is_symlink() and sha(dest / rel) == digest
                for rel, digest in manifest.items()))


def install(args):
    root = args.cache_dir / "shared-models"
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".installation-", dir=root) as scratch:
        staged = Path(scratch)
        packages = {}
        if args.span_package is not None:
            span = staged / "span-balanced"
            span.mkdir()
            output = span / "span-balanced.ajpspan"
            output.write_bytes(pack(args.span_package))
            packages[span.name] = {Path(output.name): sha(output)}
        if args.rife_models is not None:
            name, manifest = stage_rife(staged / "rife", args.rife_models, args.rife_shaders)
            packages[name] = manifest

        for name, manifest in packages.items():
            dest = root / name
            if (dest.exists() or dest.is_symlink()) and not exact(dest, manifest):
                raise ValueError(f"Ressources existantes différentes : {dest}")
        for name, manifest in packages.items():
            dest = root / name
            if not dest.exists():
                try:
                    (staged / name).rename(dest)
                except OSError:
                    if not exact(dest, manifest):
                        raise
            print(f"{dest} ({len(manifest)} ressources vérifiées)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", required=True, type=Path, help="dossier des moteurs (BackendInit::cache_dir)")
    parser.add_argument("--span-package", type=Path, help="paquet SPAN avant assemblage")
    parser.add_argument("--rife-models", type=Path, help="dossier des six graphes NCNN qualifiés")
    parser.add_argument("--rife-shaders", type=Path, help="dossier des quatre shaders du rejeu RIFE")
    args = parser.parse_args()
    if (args.rife_models is None) != (args.rife_shaders is None):
        parser.error("--rife-models et --rife-shaders s’utilisent ensemble")
    if args.span_package is None and args.rife_models is None:
        parser.error("renseigner au moins un paquet")
    try:
        install(args)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
