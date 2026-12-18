#!/usr/bin/env python3
"""Reference clips of the benches (tools/bench/clips.toml): extract them from a local episode and check their SHA256.

The videos never go into the repository (rights): the manifest only keeps the identifier and a neutral title of
the source, the start, the duration and the fingerprint of each excerpt. The clips live outside the repository,
in the folder given by --dossier (for example ~/kirari/clips). A source's fingerprint, which would designate a
machine's exact file, stays outside the repository: in sources.toml of that folder ([sources] id = "sha256"), read
before extraction if it exists.

  python3 tools/bench/clips.py extraire --source re-zero-s4e18=/path/episode.mkv --dossier ~/kirari/clips
  python3 tools/bench/clips.py verifier --dossier ~/kirari/clips
  python3 tools/bench/clips.py empreintes --dossier ~/kirari/clips   # rewrites the SHA256 values (new clip)

The excerpt is a copy of the video stream without re-encoding, in bitexact mode (without the tool's version in the
container): with the same source and the same major version of FFmpeg, the fingerprint is stable.
"""

import argparse
import hashlib
import re
import subprocess
import sys
import tomllib
from pathlib import Path

MANIFESTE = Path(__file__).with_name("clips.toml")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for bloc in iter(lambda: f.read(1 << 20), b""):
            h.update(bloc)
    return h.hexdigest()


def lire_manifeste():
    with open(MANIFESTE, "rb") as f:
        return tomllib.load(f)


def nom_fichier(clip):
    return f"{clip['nom']}.mkv"


def extraire(args):
    m = lire_manifeste()
    sources = dict(s.split("=", 1) for s in args.source)
    dossier = Path(args.dossier).expanduser()
    dossier.mkdir(parents=True, exist_ok=True)
    connues = {s["id"] for s in m["sources"]}
    locales = {}
    fichier_local = dossier / "sources.toml"
    if fichier_local.exists():
        with open(fichier_local, "rb") as f:
            locales = tomllib.load(f).get("sources", {})
    for ident, chemin in sources.items():
        if ident not in connues:
            sys.exit(f"source inconnue du manifeste : {ident}")
        attendue = locales.get(ident)
        if attendue and not args.sans_controle_source and sha256(chemin) != attendue:
            sys.exit(f"{ident} : le fichier donné n'est pas celui de {fichier_local} (SHA256 différent)")
    for clip in m["clips"]:
        if clip["source"] not in sources:
            print(f"{clip['nom']} : source {clip['source']} non donnée, sauté")
            continue
        sortie = dossier / nom_fichier(clip)
        commande = ["ffmpeg", "-v", "error", "-y", "-ss", str(clip["debut"]), "-t", str(clip["duree"]),
                    "-i", sources[clip["source"]], "-map", "0:v:0", "-c", "copy", "-map_metadata", "-1",
                    "-map_chapters", "-1", "-fflags", "+bitexact", "-flags:v", "+bitexact", str(sortie)]
        subprocess.run(commande, check=True)
        print(f"{clip['nom']} : {sortie}")
    return verifier(args)


def verifier(args):
    m = lire_manifeste()
    dossier = Path(args.dossier).expanduser()
    mauvais = 0
    for clip in m["clips"]:
        f = dossier / nom_fichier(clip)
        if not f.exists():
            print(f"{clip['nom']} : absent")
            mauvais += 1
            continue
        ok = sha256(f) == clip["sha256"]
        print(f"{clip['nom']} : {'conforme' if ok else 'EMPREINTE DIFFÉRENTE'}")
        mauvais += not ok
    return 1 if mauvais else 0


def empreintes(args):
    dossier = Path(args.dossier).expanduser()
    lignes = MANIFESTE.read_text(encoding="utf-8").splitlines(keepends=True)
    nom = None
    for i, ligne in enumerate(lignes):
        if ligne.startswith("[["):
            nom = None
        elif ligne.startswith("nom = "):
            nom = ligne.split('"')[1]
        elif ligne.startswith("sha256 = ") and nom is not None:
            f = dossier / nom_fichier({"nom": nom})
            if f.exists():
                lignes[i] = f'sha256 = "{sha256(f)}"\n'
    MANIFESTE.write_text("".join(lignes), encoding="utf-8")
    return 0


def selftest():
    m = lire_manifeste()
    noms = [c["nom"] for c in m["clips"]]
    assert len(noms) == len(set(noms)), "noms de clips en double"
    ids = {s["id"] for s in m["sources"]}
    for s in m["sources"]:
        assert "sha256" not in s, f"{s['id']} : l'empreinte d'une source reste hors du dépôt (sources.toml local)"
    for c in m["clips"]:
        assert c["source"] in ids, c["nom"]
        assert c["duree"] > 0 and c["debut"] >= 0, c["nom"]
        assert re.fullmatch(r"[0-9a-f]{64}", c["sha256"]), c["nom"]
        assert c["eprouve"], c["nom"]
    # No personal path in the manifest (rights and privacy).
    texte = MANIFESTE.read_text(encoding="utf-8")
    assert not re.search(r"/home/|/Users/|[A-Za-z]:\\\\|~/", texte), "chemin personnel dans clips.toml"
    print(f"clips.toml : {len(noms)} clips, {len(ids)} source(s), conforme")
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--selftest", action="store_true", help="contrôle du manifeste seul (CI)")
    sub = p.add_subparsers(dest="action")
    e = sub.add_parser("extraire")
    e.add_argument("--source", action="append", default=[], help="id=chemin de l'épisode local")
    e.add_argument("--dossier", required=True)
    e.add_argument("--sans-controle-source", action="store_true", help="ne pas vérifier le SHA256 local de la source")
    v = sub.add_parser("verifier")
    v.add_argument("--dossier", required=True)
    h = sub.add_parser("empreintes")
    h.add_argument("--dossier", required=True)
    a = p.parse_args()
    if a.selftest:
        return selftest()
    actions = {"extraire": extraire, "verifier": verifier, "empreintes": empreintes}
    if a.action not in actions:
        p.print_help()
        return 2
    return actions[a.action](a)


if __name__ == "__main__":
    sys.exit(main())
