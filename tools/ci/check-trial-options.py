#!/usr/bin/env python3
"""Trials have a date: no trial without a date, a measurement and a decision.

Reads the registry src/app/play/player/trial_options.h and refuses:
- a trial or a fallback without a date, or a tool with a date;
- a past date: a decision is needed (keep as default, keep as fallback, delete) or the date is pushed back with a
  justification in the PR;
- a missing reference document, or one that does not name the entry (where its measurement or recipe is written);
- a field of ExperimentalSettings (src/chain/plan/chain_settings.h) that is not in the registry, except the
  settings named in NOT_TRIALS;
- a setting called a trial or experimental, by the comment of its field (SETTING_MODELS) or by its menu tooltip
  (src/app/play/ui/menu), whose play.toml key (settings_schema.cpp) is not in the registry;
- a KIRARI_AB_ variable read in src/ ("env: bench") missing from the registry, or a registry variable that nothing
  reads any more; an Essai variable whose code compares it with "0" (on by default: a Secours);
- a compile-time gate of the chain plan (constexpr bool k...InAuto) missing from the registry;
- a trial bit of BackendInit::trials (constexpr std::uint32_t kTrial... under src/gpu) missing from kTrialBits, or
  governed by a line that is not in the registry.
A date within seven days is reported without failing. --today=YYYY-MM-DD sets the day (the script's trials).
"""
import datetime
import os
import re
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
REGISTRY = "src/app/play/player/trial_options.h"
SETTINGS = "src/chain/plan/chain_settings.h"
SETTING_MODELS = ("src/chain/plan/chain_settings.h", "src/app/play/settings/settings.h", "src/render/grade_params.h")
SCHEMA = "src/app/play/settings/settings_schema.cpp"
MENU = "src/app/play/ui/menu"
NOT_TRIALS: set[str] = set()  # none today ("Enhance local glows" is removed)
BENCH_ENV = re.compile(r'getenv\("(KIRARI_AB_\w+)"\)')
ENTRY = re.compile(r'\{"([^"]+)",\s*Trial::(\w+),\s*"([^"]*)",\s*"([^"]*)"\}')
BIT_ENTRY = re.compile(r'\{"(k\w+)",\s*"([^"]+)",\s*"([^"]*)"\}')
BIT_DECL = re.compile(r"constexpr std::uint32_t (kTrial\w+) =")
GATE_DECL = re.compile(r"constexpr bool (k\w+InAuto) =")
TRIAL_WORD = re.compile(r"\b(?:[Tt]rial|[Ee]xperimental)\b|\(test\)")
REFERENCE_CARD = "reference card"


def read(path):
    with open(os.path.join(ROOT, path), encoding="utf-8") as f:
        return f.read()


def experimental_fields(text):
    block = re.search(r"struct ExperimentalSettings \{(.*?)\n\};", text, re.S)
    if block is None:  # the structure left SETTINGS: the check must not go silent
        sys.exit(f"::error::{SETTINGS}: struct ExperimentalSettings not found")
    return re.findall(r"^\s*bool (\w+) =", block.group(1), re.M)


def sources(folder, endings=(".h", ".cpp", ".cu", ".cuh")):
    for base, _, files in os.walk(os.path.join(ROOT, folder)):
        for name in sorted(files):
            if name.endswith(endings):
                path = os.path.join(base, name)
                with open(path, encoding="utf-8") as f:
                    yield os.path.relpath(path, ROOT), f.read()


def bench_reads():
    """Each KIRARI_AB_ variable read in src/, and whether its code compares it with "0" (on by default)."""
    found = {}
    for _, text in sources("src"):
        lines = text.split("\n")
        for i, line in enumerate(lines):
            for env in BENCH_ENV.findall(line):
                zero = False
                var = re.search(r"(\w+)\s*=\s*std::getenv\(\"" + env, line)
                if var:  # the variable the value lands in, followed over the next lines
                    window = "\n".join(lines[i:i + 20])
                    name = re.escape(var.group(1))
                    zero = re.search(rf'\b{name}\b[^;]*?"0"', window) is not None
                found[env] = found.get(env, False) or zero
    return found


def schema_keys():
    """play.toml key by field name, from settings_schema.cpp (the last member of field(...))."""
    keys = {}
    for section, key, members in re.findall(r'value\("(\w+)",\s*"(\w+)",[^;]*?field\(([^)]*)\)', read(SCHEMA)):
        field = re.findall(r"::(\w+)", members)
        if field:
            keys.setdefault(field[-1], []).append(f"{section}.{key}")
    return keys


def trial_settings():
    """The fields called a trial: by the comment above them in a settings model, or by their menu tooltip."""
    fields = {}
    for path in SETTING_MODELS:
        lines = read(path).split("\n")
        for i, line in enumerate(lines):
            m = re.match(r"\s*bool (\w+) = (?:true|false);(.*)", line)
            if not m:
                continue
            comment = [m.group(2)]
            j = i - 1
            while j >= 0 and lines[j].strip().startswith("//"):
                comment.append(lines[j])
                j -= 1
            if TRIAL_WORD.search(" ".join(comment)):
                fields.setdefault(m.group(1), path)
    for path, text in sources(MENU, (".cpp",)):
        for call in re.finditer(r'panel::check\(\s*i18n::tr\("([^"]*)"\),\s*d\.([\w.]+),(.*?)\}\);', text, re.S):
            if TRIAL_WORD.search(call.group(1) + call.group(3)):
                fields.setdefault(call.group(2).split(".")[-1], path)
    return fields


def check_document(name, where, errors):
    """The cited document exists and names the entry: its measurement or its recipe is written there."""
    if not where or (where.startswith("docs/") and not os.path.exists(os.path.join(ROOT, where))):
        errors.append(f"{name}: reference missing ({where or 'empty'})")
    elif where.startswith("docs/") and name not in read(where):
        errors.append(f"{name}: not named in {where}: write its measurement there (ABBA, nsys), or its recipe")


def main(argv):
    today = datetime.datetime.now(datetime.timezone.utc).date()
    for arg in argv:
        if arg.startswith("--today="):
            today = datetime.date.fromisoformat(arg.split("=", 1)[1])
    registry = read(REGISTRY)
    entries = ENTRY.findall(registry)
    bits = BIT_ENTRY.findall(registry)
    errors, warnings, names = [], [], set()
    for name, kind, until, where in entries:
        if name in names:
            errors.append(f"{name}: twice in the registry")
        names.add(name)
        if kind == "Outil":
            if until:
                errors.append(f"{name}: a tool has no date")
        elif not until:
            errors.append(f"{name}: {kind.lower()} without a decision date")
        else:
            due = datetime.date.fromisoformat(until)
            if due < today:
                errors.append(f"{name}: decision due on {until} ({where}): make it the default, keep it as a "
                              "fallback or delete it, or push the date back with a reason")
            elif (due - today).days <= 7:
                warnings.append(f"{name}: decision due on {until} ({where})")
        check_document(name, where, errors)
    kinds = {name: kind for name, kind, _, _ in entries}
    for field in experimental_fields(read(SETTINGS)):
        if field not in NOT_TRIALS and f"experimental.{field}" not in names:
            errors.append(f"experimental.{field}: menu box missing from the registry ({REGISTRY})")
    keys = schema_keys()
    for field, path in sorted(trial_settings().items()):
        found = keys.get(field, [])
        if not found:
            errors.append(f"{field}: called a trial in {path}, but no play.toml key in {SCHEMA}")
        elif not any(key in names for key in found):
            errors.append(f"{found[0]}: called a trial in {path}, missing from the registry ({REGISTRY}, "
                          "kTrialSettings)")
    read_envs = bench_reads()
    for env in sorted(set(read_envs) - names):
        errors.append(f"{env}: bench variable missing from the registry ({REGISTRY}, kTrialEnv)")
    for env in sorted(n for n in names if n.startswith("KIRARI_AB_") and n not in read_envs):
        errors.append(f"{env}: in the registry but no longer read in src/: remove the line")
    for env in sorted(n for n, zero in read_envs.items() if zero and kinds.get(n) == "Essai"):
        errors.append(f'{env}: compared with "0", so on by default: a Secours, not an Essai')
    gates = {g for _, text in sources("src/chain") for g in GATE_DECL.findall(text)}
    for gate in sorted(gates - names):
        errors.append(f"{gate}: compile-time gate missing from the registry ({REGISTRY}, kTrialConstants)")
    for gate in sorted(n for n in names if n.endswith("InAuto") and n not in gates):
        errors.append(f"{gate}: in the registry but no longer declared in src/chain: remove the line")
    declared = {b for _, text in sources("src/gpu", (".h",)) for b in BIT_DECL.findall(text)}
    listed = set()
    for name, set_by, where in bits:
        if name in listed:
            errors.append(f"{name}: twice in kTrialBits")
        listed.add(name)
        if set_by != REFERENCE_CARD and set_by not in names:
            errors.append(f"{name}: governed by {set_by}, which is not in the registry")
        check_document(name, where, errors)
    for name in sorted(declared - listed):
        errors.append(f"{name}: trial bit missing from the registry ({REGISTRY}, kTrialBits)")
    for name in sorted(listed - declared):
        errors.append(f"{name}: in kTrialBits but no longer declared under src/gpu: remove the line")
    for line in warnings:
        print(f"::warning::{line}")
    for line in errors:
        print(f"::error::{line}")
    if errors:
        return 1
    print(f"trials: {len(entries)} in the registry and {len(bits)} bits, no date passed")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
