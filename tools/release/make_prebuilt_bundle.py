"""Prépare ou stage un paquet local de plans (Python ≥ 3.11, aucun accès réseau ni signature).

Les noms portables viennent exclusivement du journal de la construction Kirari neuve, après qualification.
Le signataire est celui de sign-file.sh, hors de cet outil ; la confiance est vérifiée dans le lecteur.
"""

import argparse
from contextlib import contextmanager
import hashlib
from pathlib import Path
import re
import stat
import sys
import tempfile
import tomllib


PORTABLE = re.compile(r"kirari-prebuilt-v1-[0-9a-f]{64}\.engine\Z")
LOCAL = re.compile(r"aji-v3-[0-9a-f]{64}\.engine\Z")
SHA256 = re.compile(r"[0-9a-f]{64}\Z")
TAG = re.compile(r"v[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.]+)?\Z")
SIGNATURE = re.compile(rb"[0-9a-fA-F]{128}[\r\n ]*\Z")
MAX_PLAN = 8 << 30
MAX_MANIFEST = 1 << 20


def real_kind(path, directory=False):
    info = path.lstat()
    reparse = getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    if reparse or not (stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode)):
        raise ValueError(f"dossier/fichier régulier attendu, sans lien : {path}")
    return info


def copy_plan(source, destination):
    info = real_kind(source)
    if not 0 < info.st_size <= MAX_PLAN:
        raise ValueError(f"taille de plan hors domaine : {source}")
    digest = hashlib.sha256()
    total = 0
    with source.open("rb") as src, destination.open("xb") as dst:
        while chunk := src.read(1 << 20):
            total += len(chunk)
            if total > info.st_size:
                raise ValueError(f"plan modifié pendant la copie : {source}")
            dst.write(chunk)
            digest.update(chunk)
    if total != info.st_size or real_kind(source).st_size != total:
        raise ValueError(f"plan modifié pendant la copie : {source}")
    return total, digest.hexdigest()


def read_small(path, limit):
    info = real_kind(path)
    if not 0 < info.st_size <= limit:
        raise ValueError(f"taille hors domaine : {path}")
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) != info.st_size:
        raise ValueError(f"fichier modifié pendant la lecture : {path}")
    return data


@contextmanager
def new_output(destination):
    real_kind(destination.parent, directory=True)
    if destination.exists() or destination.is_symlink():
        raise ValueError(f"la destination existe déjà : {destination}")
    with tempfile.TemporaryDirectory(prefix=".kirari-prebuilt-", dir=destination.parent) as temp:
        stage = Path(temp) / "bundle"
        stage.mkdir()
        yield stage
        if destination.exists() or destination.is_symlink():
            raise ValueError(f"la destination existe déjà : {destination}")
        stage.rename(destination)


def create(args):
    entries = {}
    for pair in args.plan:
        name, sep, path = pair.partition("=")
        source = Path(path)
        if not sep or not PORTABLE.fullmatch(name) or name in entries or not LOCAL.fullmatch(source.name):
            raise ValueError(f"association de noms invalide ou en double : {pair}")
        entries[name] = source
    with new_output(args.out) as stage:
        manifest = f'version = 1\ntag = "{args.tag}"\n'
        for name, source in sorted(entries.items()):
            size, digest = copy_plan(source, stage / name)
            manifest += f'[[plan]]\nname = "{name}"\nsize = {size}\nsha256 = "{digest}"\n'
        data = manifest.encode("ascii")
        if len(data) > MAX_MANIFEST:
            raise ValueError("manifeste trop grand")
        (stage / "plans.toml").write_bytes(data)
    print(f"{args.out / 'plans.toml'} à signer après qualification (tools/release/sign-file.sh)")


def stage(args):
    real_kind(args.source, directory=True)
    text = read_small(args.source / "plans.toml", MAX_MANIFEST)
    signature = read_small(args.source / "plans.toml.sig", 512)
    if not SIGNATURE.fullmatch(signature):
        raise ValueError("signature du manifeste mal formée")
    manifest = tomllib.loads(text.decode("utf-8"))
    if (set(manifest) != {"version", "tag", "plan"} or type(manifest["version"]) is not int
            or manifest["version"] != 1 or manifest["tag"] != args.tag
            or not isinstance(manifest["plan"], list) or not manifest["plan"]):
        raise ValueError("format ou étiquette du manifeste incompatible")
    names = set()
    with new_output(args.out) as output:
        for entry in manifest["plan"]:
            if (not isinstance(entry, dict) or set(entry) != {"name", "size", "sha256"}
                    or not isinstance(entry["name"], str) or not PORTABLE.fullmatch(entry["name"])
                    or entry["name"] in names or type(entry["size"]) is not int
                    or not 0 < entry["size"] <= MAX_PLAN or not isinstance(entry["sha256"], str)
                    or not SHA256.fullmatch(entry["sha256"])):
                raise ValueError("entrée du manifeste invalide ou en double")
            name = entry["name"]
            names.add(name)
            size, digest = copy_plan(args.source / name, output / name)
            if size != entry["size"] or digest != entry["sha256"]:
                raise ValueError(f"plan incompatible avec le manifeste : {name}")
        # Copie à l'identique, pas de sérialisation TOML après la signature.
        (output / "plans.toml").write_bytes(text)
        (output / "plans.toml.sig").write_bytes(signature)
    print(f"{len(names)} plans copiés dans {args.out} ; signature authentifiée à l'ouverture par le lecteur")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    create_parser = commands.add_parser("create", help="fabrique un dossier neuf et son manifeste non signé")
    create_parser.add_argument("plan", nargs="+", help="association nom-portable=chemin-local.engine du journal")
    create_parser.set_defaults(action=create)
    stage_parser = commands.add_parser("stage", help="copie les fichiers du manifeste signé dans le paquet")
    stage_parser.add_argument("--source", type=Path, required=True)
    stage_parser.set_defaults(action=stage)
    for command in (create_parser, stage_parser):
        command.add_argument("--tag", required=True, help="étiquette de la version du lecteur, vX.Y.Z[-rc.N]")
        command.add_argument("--out", type=Path, required=True, help="destination neuve")
    args = parser.parse_args()
    try:
        if not TAG.fullmatch(args.tag):
            raise ValueError("étiquette de version du lecteur attendue")
        args.action(args)
    except (OSError, ValueError) as error:
        print(f"plans préconstruits : {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
