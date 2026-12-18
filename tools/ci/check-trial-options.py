#!/usr/bin/env python3
"""Trials have a date: no trial without a date, a measurement and a decision.

Reads the registry src/app/play/player/trial_options.h (trial options and "(test)" boxes of the menu) and refuses:
- a trial or a fallback without a date, or a tool with a date;
- a past date: a decision is needed (keep as default, keep as fallback, delete) or the date is pushed back with a
  justification in the PR;
- a missing reference document;
- a field of ExperimentalSettings (src/app/play/settings/settings.h) that is not in the registry, except the
  settings named in NOT_TRIALS;
- a KIRARI_AB_ variable read in src/ ("env: banc") missing from the registry, or a registry variable that nothing
  reads any more.
A date within seven days is reported without failing. --today=YYYY-MM-DD sets the day (the script's trials).
"""
import datetime
import os
import re
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
REGISTRY = "src/app/play/player/trial_options.h"
SETTINGS = "src/chain/plan/chain_settings.h"
NOT_TRIALS: set[str] = set()  # none today ("Enhance local glows" is removed)
BENCH_ENV = re.compile(r'getenv\("(KIRARI_AB_\w+)"\)')
ENTRY = re.compile(r'\{"([^"]+)",\s*Trial::(\w+),\s*"([^"]*)",\s*"([^"]*)"\}')


def read(path):
    with open(os.path.join(ROOT, path), encoding="utf-8") as f:
        return f.read()


def experimental_fields(text):
    block = re.search(r"struct ExperimentalSettings \{(.*?)\n\};", text, re.S)
    if block is None:  # the structure left SETTINGS: the check must not go silent
        sys.exit(f"::error::{SETTINGS} : struct ExperimentalSettings introuvable")
    return re.findall(r"^\s*bool (\w+) =", block.group(1), re.M)


def bench_envs():
    found = set()
    for base, _, files in os.walk(os.path.join(ROOT, "src")):
        for name in files:
            if name.endswith((".h", ".cpp", ".cu", ".cuh")):
                with open(os.path.join(base, name), encoding="utf-8") as f:
                    found.update(BENCH_ENV.findall(f.read()))
    return found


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
    read_envs = bench_envs()
    for env in sorted(read_envs - names):
        errors.append(f"{env} : variable de banc absente du registre ({REGISTRY}, kTrialEnv)")
    for env in sorted(n for n in names if n.startswith("KIRARI_AB_") and n not in read_envs):
        errors.append(f"{env} : au registre mais plus lue dans src/ : retirer la ligne")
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
