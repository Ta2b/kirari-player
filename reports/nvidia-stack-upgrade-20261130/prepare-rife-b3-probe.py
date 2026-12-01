#!/usr/bin/env python3
"""Remplace une unité C++ de la pile exacte dans un stage diagnostique privé."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess


REPORT = Path(__file__).resolve().parent
ROOT = REPORT.parents[1]
BASE = ROOT / "build/chantier-nvidia/upgrade-11.5-20261130"
BUILD = BASE / "build"
SRC = BASE / "src/src/gpu/cuda/backend/rife_native_mix.cpp"
ORIGINAL_TARGET = "src/gpu/cuda/backend/kirari_backend_tensorrt.so"
ORIGINAL_OBJ = "src/gpu/cuda/backend/CMakeFiles/kirari_backend_tensorrt.dir/rife_native_mix.cpp.o"
STAGE = BASE / "export-dither-control/stage"
PROFILE = BASE / "combined-11.5/profil"
OUT = BASE / "export-b3-f16-probe"
OVERLAY = OUT / SRC.name
OBJ = OUT / Path(ORIGINAL_OBJ).name
TARGET = OUT / "stage/kirari_backend_tensorrt.so"
EXPECTED_MODULE = "bf9eff907b8440cbc9fdc20e1b686a55f6cd0ec3add5735640282288adc41dd4"
B4_SEPARATE = False


def use_b4_separate():
    global OUT, OVERLAY, OBJ, TARGET, B4_SEPARATE
    B4_SEPARATE = True
    OUT = BASE / "export-b4-separate-probe"
    OVERLAY, OBJ, TARGET = OUT / OVERLAY.name, OUT / OBJ.name, OUT / "stage" / TARGET.name


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def patched():
    require(sha(SRC) == "2aef40fe091694f08cbaea72f2bc1eddac07bfaeecf0dc5f662671e39863fec3",
            "Unité source originale différente")
    text = SRC.read_text()
    prefix, divider, scope = text.partition("RifeFusedEngine::try_cached(")
    require(divider and divider not in scope, "Site de sonde absent ou ambigu")

    def insert_before(site, addition):
        nonlocal scope
        require(scope.count(site) == 1, f"Site d'injection absent ou ambigu : {site}")
        scope = scope.replace(site, addition + site, 1)

    if B4_SEPARATE:
        insert_before("  Pair pair;\n", r'''  const bool b4_probe = w == 1920 && h == 1088 && plan_.blocks == 5;
  if (b4_probe && (verdict.options != Options{4, 0, 0, 0, 3, 1} || !verdict.apart.empty() ||
                    !verdict.staged || !verdict.fused_end))
    return refuse(RefusalCode::ModelMismatch, "B4-END-PROBE contrat de départ différent");
  const bool active_end = verdict.fused_end && !b4_probe;
''')
        insert_before("  settle(held ? route : std::vector<int>{}, verdict.fused_end);\n", r'''  if (b4_probe && !held)
    return abandon(Refusal{RefusalCode::ModelMismatch,
                           std::format("B4-END-PROBE refusé par la garde intacte : {:.6f} dB", db)});
''')
        for site in ("set_fused_end(verdict.fused_end)",
                     "settle(held ? route : std::vector<int>{}, verdict.fused_end)",
                     'verdict.fused_end ? "fondue" : "à part"'):
            require(scope.count(site) == 1, "Fin fusionnée absente ou ambiguë")
            scope = scope.replace(site, site.replace("verdict.fused_end", "active_end"), 1)
        insert_before("  return CachedTrial{.held = held, .lines = std::move(lines)};\n", r'''  if (b4_probe)
    lines.emplace_back("B4-END-PROBE bloc3=3 bloc4=1 staged=1 fused_end=1->0 guard=pass");
''')
        return prefix + divider + scope

    insert_before("  Pair pair;\n", r'''  const bool b3_probe = w == 1920 && h == 1088 && plan_.blocks == 5;
  auto active_options = verdict.options;
  int baseline_b3 = -1;
  if (b3_probe) {
    if (verdict.options != Options{4, 0, 0, 0, 3, 1} || !verdict.apart.empty() ||
        !verdict.staged || !verdict.fused_end)
      return refuse(RefusalCode::ModelMismatch, "B3-PROBE contrat de départ différent");
    baseline_b3 = route[4];
    route[4] = route[5];  // index 0=encodeur ; B4 charge déjà le réseau tout-f16
    active_options[4] = verdict.options[5];
  }
''')
    insert_before("  // La colle que l'essai avait gardée", r'''  if (b3_probe && natives_[static_cast<std::size_t>(baseline_b3)]->glues(3) !=
                      natives_[static_cast<std::size_t>(route[4])]->glues(3))
    return abandon(Refusal{RefusalCode::ModelMismatch, "B3-PROBE la colle B3 changerait"});
''')
    insert_before("  settle(held ? route : std::vector<int>{}, verdict.fused_end);\n", r'''  if (b3_probe && !held)
    return abandon(Refusal{RefusalCode::ModelMismatch,
                           std::format("B3-PROBE refusé par la garde intacte : {:.6f} dB", db)});
''')
    name = "mix_name(verdict.options), verdict.fused_end"
    require(scope.count(name) == 1, "Libellé précis de la route introuvable")
    scope = scope.replace(name, "mix_name(active_options), verdict.fused_end")
    insert_before("  return CachedTrial{.held = held, .lines = std::move(lines)};\n", r'''  if (b3_probe)
    lines.emplace_back("B3-PROBE option=3->1 bloc4=1 staged=1 fused_end=1 guard=pass");
''')
    return prefix + divider + scope


def commands():
    require(sha(BUILD / ORIGINAL_TARGET) == sha(STAGE / "kirari_backend_tensorrt.so") == EXPECTED_MODULE,
            "Module de référence différent")
    entries = json.loads((BUILD / "compile_commands.json").read_text())
    forms = [e for e in entries if Path(e["file"]) == SRC and Path(e["directory"]) == BUILD]
    require(len(forms) == 1, "Unité de compilation absente ou ambiguë")
    compile_cmd = shlex.split(forms[0]["command"])
    for flag, expected, new in (("-o", ORIGINAL_OBJ, OBJ), ("-c", str(SRC), OVERLAY)):
        i = compile_cmd.index(flag) + 1
        require(compile_cmd[i] == expected, f"Argument de compilation inattendu : {flag}")
        compile_cmd[i] = str(new)

    full = subprocess.check_output(["ninja", "-t", "commands", ORIGINAL_TARGET], cwd=BUILD, text=True)
    last = shlex.split(full.splitlines()[-1])
    require(last[:2] == [":", "&&"] and last[-2:] == ["&&", ":"], "Étape de lien inattendue")
    link_cmd = last[2:-2]
    target_at = link_cmd.index("-o") + 1
    require("&&" not in link_cmd and link_cmd[target_at] == ORIGINAL_TARGET, "Cible de lien inattendue")
    require(link_cmd.count(ORIGINAL_OBJ) == 1, "Objet à remplacer introuvable ou ambigu")
    link_cmd[target_at] = str(TARGET)
    link_cmd[link_cmd.index(ORIGINAL_OBJ)] = str(OBJ)
    dep = "-Wl,--dependency-file=src/gpu/cuda/backend/CMakeFiles/kirari_backend_tensorrt.dir/link.d"
    require(link_cmd.count(dep) == 1, "Fichier de dépendances de lien inattendu")
    link_cmd[link_cmd.index(dep)] = f"-Wl,--dependency-file={OUT / 'link.d'}"
    return compile_cmd, link_cmd


def stage():
    TARGET.parent.mkdir()
    for path in STAGE.iterdir():
        if path.name == "kirari":
            # /proc/self/exe doit désigner ce stage, pas le répertoire témoin.
            subprocess.run(["cp", "-a", "--reflink=always", str(path), str(TARGET.parent / path.name)], check=True)
        elif path.name != TARGET.name:
            (TARGET.parent / path.name).symlink_to(path, target_is_directory=path.is_dir())
    subprocess.run(["cp", "-a", "--reflink=always", str(PROFILE), str(OUT / "profil")], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--b4-separate-end", action="store_true")
    args = parser.parse_args()
    if args.b4_separate_end:
        use_b4_separate()
    compile_cmd, link_cmd = commands()
    source = patched()
    print(f"Un objet C++ remplacé, aucun noyau recompilé, variante : {TARGET}", flush=True)
    if not args.build:
        return
    require(shutil.disk_usage(BASE).free >= 3 * 1024**3 + 64 * 1024**2, "Réserve disque de build insuffisante")
    with open("/run/user/1000/kirari-banc-zml-1000.lock", "rb") as one, (
            ROOT / "build/chantier-nvidia/rtx.lock").open("rb") as two:
        for lock in (one, two):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        OUT.mkdir()
        stage()
        OVERLAY.write_text(source)
        (OUT / "commands.json").write_text(json.dumps([compile_cmd, link_cmd], indent=2) + "\n")
        with (OUT / "build.log").open("wb") as stream:
            for command in (compile_cmd, link_cmd):
                subprocess.run(command, cwd=BUILD, stdout=stream, stderr=subprocess.STDOUT, check=True)
        blob = TARGET.read_bytes()
        anchor = b"B4-END-PROBE bloc3=3" if B4_SEPARATE else b"B3-PROBE option=3->1"
        require(sha(TARGET) != EXPECTED_MODULE and anchor in blob,
                "La variante n'est pas dans le module")
        paths = (SRC, OVERLAY, BUILD / ORIGINAL_OBJ, OBJ, TARGET, STAGE / "kirari", TARGET.parent / "kirari",
                 BUILD / ORIGINAL_TARGET)
        (OUT / "build.sha256").write_text("".join(f"{sha(p)}  {p}\n" for p in paths))


if __name__ == "__main__":
    main()
