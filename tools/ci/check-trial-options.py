#!/usr/bin/env python3
"""Les essais ont une date (CLAUDE.md : pas d'essai sans date, mesure et décision).

Lit le registre src/app/play/player/trial_options.h (options d'essai et cases « (test) » du menu) et refuse :
- un essai ou un secours sans date, ou un outil avec une date ;
- une date passée : il faut décider (garder par défaut, garder en secours, supprimer) ou repousser la date en
  le justifiant dans la PR ;
- un document de référence absent ;
- un champ de ExperimentalSettings (src/app/play/settings/settings.h) qui n'est pas au registre, sauf les
  réglages nommés dans NOT_TRIALS.
Une date dans les sept jours est signalée sans échec. --today=AAAA-MM-JJ fixe le jour (essais du script).
"""
import datetime
import os
import re
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
REGISTRY = "src/app/play/player/trial_options.h"
SETTINGS = "src/app/play/settings/settings.h"
NOT_TRIALS = {"effect_glow"}  # « Enhance local glows » : un réglage du menu Couleur, pas un essai
ENTRY = re.compile(r'\{"([^"]+)",\s*Trial::(\w+),\s*"([^"]*)",\s*"([^"]*)"\}')


def read(path):
    with open(os.path.join(ROOT, path), encoding="utf-8") as f:
        return f.read()


def experimental_fields(text):
    block = re.search(r"struct ExperimentalSettings \{(.*?)\n\};", text, re.S)
    return re.findall(r"^\s*bool (\w+) =", block.group(1), re.M) if block else []


def main(argv):
    today = datetime.datetime.now(datetime.timezone.utc).date()
    for arg in argv:
        if arg.startswith("--today="):
            today = datetime.date.fromisoformat(arg.split("=", 1)[1])
    entries = ENTRY.findall(read(REGISTRY))
    errors, warnings, names = [], [], set()
    for name, kind, until, where in entries:
        if name in names:
            errors.append(f"{name} : deux fois au registre")
        names.add(name)
        if kind == "Outil":
            if until:
                errors.append(f"{name} : un outil n'a pas de date")
        elif not until:
            errors.append(f"{name} : {kind.lower()} sans date de décision")
        else:
            due = datetime.date.fromisoformat(until)
            if due < today:
                errors.append(f"{name} : décision attendue le {until} ({where}) : garder par défaut, garder en "
                              "secours ou supprimer, ou repousser la date en le justifiant")
            elif (due - today).days <= 7:
                warnings.append(f"{name} : décision attendue le {until} ({where})")
        if not where or (where.startswith("docs/") and not os.path.exists(os.path.join(ROOT, where))):
            errors.append(f"{name} : référence absente ({where or 'vide'})")
    for field in experimental_fields(read(SETTINGS)):
        if field not in NOT_TRIALS and f"experimental.{field}" not in names:
            errors.append(f"experimental.{field} : case du menu absente du registre ({REGISTRY})")
    for line in warnings:
        print(f"::warning::{line}")
    for line in errors:
        print(f"::error::{line}")
    if errors:
        return 1
    print(f"essais : {len(entries)} au registre, aucune date passée")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
