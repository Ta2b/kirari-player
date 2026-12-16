#!/usr/bin/env python3
"""Un test caché de Catch2 (étiquette « [.nom] ») ne tourne que si quelqu'un le demande par son nom.

Pour chaque dossier tests/unit/<module>, chaque étiquette cachée de ses TEST_CASE doit être :
- enregistrée par son CMakeLists.txt (kirari_add_hardware_tests, ou add_test avec le filtre « [nom] ») ;
- ou lancée par un workflow de .github/workflows sur le binaire de ce dossier ;
- ou nommée dans MANUAL, avec la raison pour laquelle elle reste à la main.
À l'inverse, un groupe enregistré sans aucun TEST_CASE qui le porte est refusé : Catch2 ne lance alors rien et le
test échoue (ou se compte sauté) sans rien dire de ce qui manque.
Sans construction : les sources, les CMakeLists.txt et les workflows sont lus tels quels.
"""
import glob
import os
import re
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

# Les cas cachés voulus à la main : des bancs qui impriment des temps, des mesures sans seuil.
MANUAL = {
    ("backend_cuda", "bench"): "banc du backend CUDA, des temps à lire",
    ("backend_cuda", "banc_croise"): "banc croisé Vulkan contre CUDA à la même charge, des temps à lire",
    ("vk_backend", "conv_ecritures_banc"): "banc des écritures de convolution, des temps à lire",
    ("vk_backend", "transposee_banc"): "banc de la transposée, des temps à lire",
    ("vk_backend", "wino_tuiles_banc"): "banc des tuiles de Winograd, des temps à lire",
    ("vk_backend", "coopmat_grilles_banc"): "banc de coopmat sur les petites grilles, des temps à lire",
    ("vk_backend", "drba_fused_banc"): "banc de DistilDRBA fusionné, des temps à lire",
    ("vk_backend", "files_banc"): "banc des files de calcul, le même réseau sur chaque file, des temps à lire",
    ("vk_backend", "tfix_fused_banc"): "banc de TemporalFix fusionné, des temps et le profil à lire",
    ("vk_backend", "drba_tetes_banc"): "banc des têtes de bloc de DistilDRBA, des temps à lire",
    ("vk_backend", "rife_fused_banc"): "banc du RIFE fusionné, des temps à lire",
    ("vk_backend", "rife_fused_banc_tailles"): "banc du RIFE fusionné hors des tailles des tables, des temps à lire",
    ("vk_backend", "isa_audit"): "audit du code machine sous la cale drm-shim de Mesa, des statistiques à lire",
    ("vk_backend", "isa_audit_candidats"): "audit du code machine de chaque candidat, des statistiques à lire",
    ("vk_backend", "releve_table"): "relevé d'une table pré-réglée sur la carte du poste, un cache à relire",
    ("vk_compute", "attente_hote_banc"): "banc de l'attente hôte sous Vulkan (réveils, lots qui s'attendent), des temps à lire",
    ("render", "mesure"): "mesures du grade à lire en nits, sans seuil",
}

CASE = re.compile(r"\b(?:TEST_CASE|TEST_CASE_METHOD|TEMPLATE_TEST_CASE|SCENARIO)\s*\((.*?)\)\s*\{", re.S)
TAG = re.compile(r"\[(\.?)([A-Za-z0-9_]+)\]")
HARDWARE = re.compile(r"kirari_add_hardware_tests\s*\(([^)]*)\)", re.S)
ADD_TEST = re.compile(r"add_test\s*\(.*?COMMAND\s+\S+\s+\"(\[[^\"]+\])\"", re.S)
WORKFLOW_RUN = re.compile(r"tests/unit/(\w+)/kirari_\w+(?:\.exe)?\"?\s+\"([^\"]+)\"")


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def strip_cmake_comments(text):
    return "\n".join(line.split("#", 1)[0] for line in text.splitlines())


def tags_of(module_dir):
    """Les étiquettes des TEST_CASE du dossier : {nom: caché ?}."""
    tags = {}
    for path in sorted(glob.glob(os.path.join(module_dir, "**", "*.cpp"), recursive=True)):
        for case in CASE.finditer(read(path)):
            for hidden, name in TAG.findall(case.group(1)):
                tags[name] = tags.get(name, False) or hidden == "."
    return tags


def registered_in(cmake_path):
    if not os.path.isfile(cmake_path):
        return set()
    text = strip_cmake_comments(read(cmake_path))
    names = set()
    for call in HARDWARE.finditer(text):
        names.update(call.group(1).split()[3:])  # cible, étiquette, délai, puis les groupes
    for spec in ADD_TEST.findall(text):
        names.update(name for _, name in TAG.findall(spec))
    return names


def run_by_workflows():
    runs = {}
    for path in glob.glob(os.path.join(ROOT, ".github", "workflows", "*.yml")):
        for module, spec in WORKFLOW_RUN.findall(read(path)):
            runs.setdefault(module, set()).update(name for _, name in TAG.findall(spec))
    return runs


def main():
    errors = []
    workflows = run_by_workflows()
    seen_manual = set()
    for module_dir in sorted(glob.glob(os.path.join(ROOT, "tests", "unit", "*", ""))):
        module = os.path.basename(os.path.dirname(module_dir))
        tags = tags_of(module_dir)
        cmake = os.path.join(module_dir, "CMakeLists.txt")
        registered = registered_in(cmake)
        launched = registered | workflows.get(module, set())
        for name, hidden in sorted(tags.items()):
            if not hidden:
                continue
            if (module, name) in MANUAL:
                seen_manual.add((module, name))
                continue
            if name not in launched:
                errors.append(f"tests/unit/{module} : [.{name}] n'est enregistré nulle part "
                              f"(kirari_add_hardware_tests, ou MANUAL de {os.path.basename(__file__)})")
        for name in sorted(registered - set(tags)):
            errors.append(f"tests/unit/{module}/CMakeLists.txt : le groupe « {name} » n'a aucun TEST_CASE")
    for module, name in sorted(set(MANUAL) - seen_manual):
        if not os.path.isdir(os.path.join(ROOT, "tests", "unit", module)):
            continue  # le module entier est parti (ou un dépôt d'essai de test-ci-scripts.sh)
        errors.append(f"MANUAL : [.{name}] n'existe plus dans tests/unit/{module}, l'entrée est à retirer")
    for error in errors:
        print(f"::error::{error}", file=sys.stderr)
    if errors:
        return 1
    print("tests cachés : chacun enregistré, lancé par un workflow ou gardé à la main pour sa raison")
    return 0


if __name__ == "__main__":
    sys.exit(main())
