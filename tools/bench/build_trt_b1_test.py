#!/usr/bin/env python3
"""Mini-relink privé des tests B1/B2 avec les commandes et objets existants de Ninja.

Pas de CMake, ni de rebuild du module fixture ou du lecteur. --execute seulement
sur autorisation CPU ; le lancement du test matériel reste une commande séparée.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess


ROOT = Path(__file__).resolve().parents[2]
TARGET_DIR = "tests/unit/backend_tensorrt"
TARGET = f"{TARGET_DIR}/kirari_backend_tensorrt_tests"
OBJECT_DIR = f"{TARGET_DIR}/CMakeFiles/kirari_backend_tensorrt_tests.dir"


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def value(args: list[str], flag: str) -> str:
    assert args.count(flag) == 1, (flag, args)
    return args[args.index(flag) + 1]


def replacing(args: list[str], flag: str, new: str) -> list[str]:
    result = args.copy()
    result[result.index(flag) + 1] = new
    return result


def compile_command(template: list[str], source: Path, output: Path,
                    fixture: Path | None = None) -> list[str]:
    args = replacing(template, "-c", str(source))
    args = replacing(args, "-o", str(output))
    # Aucun fichier de dépendances ni horodatage ne change dans le build d'origine.
    args.remove("-MD")
    for flag in ("-MT", "-MF"):
        index = args.index(flag)
        del args[index:index + 2]
    if fixture is not None:
        prefix = "-DKIRARI_BACKEND_TENSORRT="
        matches = [i for i, arg in enumerate(args) if arg.startswith(prefix)]
        assert len(matches) == 1
        args[matches[0]] = f'{prefix}"{fixture}"'
    return args


def dependencies(build: Path, objects: list[str]) -> dict[str, list[Path]]:
    """Le vrai graphe de dépendances des objets réutilisés, y compris inclusions transitives."""
    data = subprocess.run(["ninja", "-C", str(build), "-t", "deps", *objects],
                          check=True, text=True, capture_output=True).stdout
    result = {}
    current = None
    for line in data.splitlines():
        if not line.startswith(" "):
            current = line.split(": #deps", 1)[0] if ": #deps" in line else None
            if current is not None:
                result[current] = []
            continue
        if current is None:
            continue
        path = Path(line.strip())
        if not path.is_absolute():
            path = build / path
        result[current].append(path.resolve())
    return result


SENSITIVE_HEADERS = {
    ROOT / "src/gpu/graph_book.h",
    *(ROOT / "src/gpu/cuda/backend" / name for name in (
        "trt_engine.h", "trt_capture_calls.h", "trt_captured_call.h", "fused_graphs.h",
        "fused_captured_graphs.h", "rife_fused_engine.h")),
}


def plan(build: Path, output: Path, registry: bool = False,
         fixture_override: Path | None = None, tfix_model_dir: Path | None = None) -> dict:
    raw = subprocess.run(["ninja", "-C", str(build), "-t", "commands", TARGET],
                         check=True, text=True, capture_output=True).stdout
    commands = [shlex.split(line) for line in raw.splitlines() if line]
    compiling = [cmd for cmd in commands if "-c" in cmd and "-o" in cmd and
                 value(cmd, "-o").startswith(OBJECT_DIR + "/")]
    lookup = {Path(value(cmd, "-c")).name: cmd for cmd in compiling}
    original_objects = [value(cmd, "-o") for cmd in compiling]
    deps = dependencies(build, original_objects)
    stale = {}
    sensitive = {}
    for name, cmd in lookup.items():
        obj = value(cmd, "-o")
        obj_path = build / obj
        if not obj_path.is_file():
            continue
        assert obj in deps and deps[obj], f"dépendances Ninja absentes pour {obj}"
        sensitive[name] = [str(p.relative_to(ROOT)) for p in deps[obj] if p in SENSITIVE_HEADERS]
        outdated = [str(p.relative_to(ROOT)) for p in deps[obj] if p.is_relative_to(ROOT) and p.is_file()
                    and p.stat().st_mtime_ns > obj_path.stat().st_mtime_ns]
        if outdated:
            stale[name] = outdated
    specs = {
        "trt_engine.cpp": ("trt_engine.cpp", ROOT / "src/gpu/cuda/backend"),
        "trt_engine_graphs.cpp": ("trt_engine_graphs.cpp", ROOT / "src/gpu/cuda/backend"),
        "trt_captured_call.cpp": ("trt_engine_graphs.cpp", ROOT / "src/gpu/cuda/backend"),
        "trt_capsule_test.cpp": ("trt_capsule_test.cpp", ROOT / TARGET_DIR),
        "trt_fused_capsules_test.cpp": ("trt_capsule_test.cpp", ROOT / TARGET_DIR),
    }
    if registry:
        # Recompiler aussi A/B1 avec la définition de GraphBook désormais commune (ODR), même
        # si ses instances n'utilisent que le délai historique de defer_warm.
        specs.update({
            "fused_captured_graphs.cpp": ("trt_engine_graphs.cpp", ROOT / "src/gpu/cuda/backend"),
            "fused_capture_registry_test.cpp": ("trt_capsule_test.cpp", ROOT / TARGET_DIR),
        })
    if fixture_override is not None:
        assert fixture_override.is_file(), fixture_override
        specs["backend_fixture.cpp"] = ("backend_fixture.cpp", ROOT / TARGET_DIR)
        # Le test fait des static_cast vers RifeFusedEngine et appelle ses inline privés. La
        # frontière backend publique reste stable mais CE layout n'est pas l'ABI du module.
        if registry:
            specs["rife_fused_encode_test.cpp"] = ("rife_fused_encode_test.cpp", ROOT / TARGET_DIR)
        if tfix_model_dir is not None:
            assert registry and (tfix_model_dir / "temporalfix_s3_v1_op18_fp16.onnx").is_file()
            # Le cache Ninja historique ne contient pas encore le nouveau test et
            # son layout privé TfixWindowEngine ; utiliser un objet test du même module.
            specs["tfix_fused_test.cpp"] = ("drba_fused_test.cpp", ROOT / TARGET_DIR)
        # Ne pas oublier un consommateur indirect : tout objet existant devenu périmé est refait.
        for name in stale:
            if name not in specs:
                specs[name] = (name, Path(value(lookup[name], "-c")).parent)
    else:
        # La fixture historique n'a que le rôle de constructeur des plans pour les tests unitaires
        # B1/B2. Ne pas lier le test qui lit/écrit le layout privé RIFE de l'ancien module.
        stale_unhandled = set(stale) - set(specs) - {"rife_fused_encode_test.cpp"}
        assert not stale_unhandled, f"objets de test périmés supplémentaires : {sorted(stale_unhandled)}"
    assert len(lookup) == len(compiling), "commandes d'objets ambiguës"
    assert all(template_name in lookup for template_name, _ in specs.values())
    # Tous les consommateurs test directs de TrtEngine (layout interne modifié) sont recompilés.
    consumers = {path.name for path in (ROOT / TARGET_DIR).glob("*.cpp")
                 if path.name in lookup or path.name in specs
                 if '"gpu/cuda/backend/trt_engine.h"' in path.read_text() or
                 '"gpu/cuda/backend/gmfss_trial.h"' in path.read_text()}
    assert consumers <= set(specs), f"autres consommateurs à recompiler : {consumers - set(specs)}"
    replacement = {}
    additions = []
    compiles = []
    compile_dependencies = {}
    estimate = (build / TARGET).stat().st_size
    for name, (template_name, folder) in specs.items():
        src = folder / name
        assert src.is_file(), src
        dst = output / (name + ".o")
        actual_template = name if name in lookup else template_name
        original = value(lookup[actual_template], "-o")
        estimate_path = build / original
        if not estimate_path.is_file():
            estimate_path = build / value(lookup[template_name], "-o")
        estimate += estimate_path.stat().st_size
        if name in lookup:
            replacement[original] = str(dst)
        else:
            additions.append(str(dst))
        cmd = compile_command(lookup[actual_template], src, dst, fixture_override)
        if name == "tfix_fused_test.cpp" and tfix_model_dir is not None:
            cmd = [a for a in cmd if not a.startswith("-DKIRARI_TFIX_MODEL_DIR=")]
            cmd.append(f'-DKIRARI_TFIX_MODEL_DIR="{tfix_model_dir}"')
        compiles.append(cmd)
        compile_dependencies[str(src)] = [str(p) for p in deps.get(original, ()) if p.is_relative_to(ROOT)]

    links = [cmd for cmd in commands if "-o" in cmd and value(cmd, "-o") == TARGET]
    assert len(links) == 1, "commande de lien Ninja ambiguë"
    link = links[0]
    assert link[:2] == [":", "&&"] and link[-2:] == ["&&", ":"], link[:3]
    link = link[2:-2]
    assert all(link.count(path) == 1 for path in replacement)
    for obj in link:
        if obj.endswith(".o") and obj not in replacement:
            assert (build / obj).is_file(), obj
    link = [replacement.get(arg, arg) for arg in link]
    dropped = []
    if fixture_override is None:
        old_rife = value(lookup["rife_fused_encode_test.cpp"], "-o")
        assert link.count(old_rife) == 1
        link.remove(old_rife)
        dropped.append(old_rife)
    index = link.index("-o")
    link[index:index] = additions
    binary = output / ("kirari_backend_tensorrt_tests_b2" if registry else "kirari_backend_tensorrt_tests_b1")
    link = replacing(link, "-o", str(binary))
    link = [arg for arg in link if not arg.startswith("-Wl,--dependency-file=")]

    flags = lookup["trt_capsule_test.cpp"]
    def macro(name: str) -> Path:
        prefix = f"-D{name}="
        matches = [arg[len(prefix):].strip('"') for arg in flags if arg.startswith(prefix)]
        assert len(matches) == 1, name
        return Path(matches[0])

    fixture = fixture_override or macro("KIRARI_BACKEND_TENSORRT")
    assert fixture.is_file(), fixture
    model = macro("KIRARI_SPAN_MODEL")
    assert model.is_file(), model
    return {"build": str(build), "output": str(output), "binary": str(binary),
            "fixture": str(fixture), "fixture_sha256": digest(fixture), "model": str(model),
            "registry": registry,
            "fixture_role": "module candidat explicite" if fixture_override else "module existant (fournisseur de plans pour tests unitaires)",
            "cache": str(macro("KIRARI_TEST_CACHE_DIR")), "estimated_bytes": estimate,
            "compiles": compiles, "link": link, "compile_dependencies": compile_dependencies,
            "stale_original_objects": stale, "sensitive_header_consumers": {k: v for k, v in sensitive.items() if v},
            "dropped_test_objects": dropped}


def reuse_compiles(info: dict, manifest: Path) -> None:
    """Réparer un exécutable privé sans écraser l'essai rouge ni recompiler ses TU déjà identiques."""
    prior = json.loads(manifest.read_text(encoding="utf-8"))
    assert prior["build"] == info["build"] and prior["registry"] == info["registry"]
    assert prior["fixture"] == info["fixture"] and prior["fixture_sha256"] == info["fixture_sha256"]
    old_binary = Path(prior["binary"])
    assert old_binary.is_file() and digest(old_binary) == prior["binary_sha256"]
    assert manifest.parent == Path(prior["output"])
    by_source = {value(cmd, "-c"): cmd for cmd in prior["compiles"]}
    assert len(by_source) == len(prior["compiles"])
    keep = []
    reused = {}
    for command in info["compiles"]:
        source, output = value(command, "-c"), value(command, "-o")
        previous = by_source.get(source)
        if previous is None or replacing(command, "-o", "OUTPUT") != replacing(previous, "-o", "OUTPUT"):
            keep.append(command)
            continue
        old_object = Path(value(previous, "-o"))
        assert old_object.parent == manifest.parent
        relevant = {Path(source), *SENSITIVE_HEADERS, *map(Path, info["compile_dependencies"].get(source, ()))}
        if (not old_object.is_file() or any(not p.is_file() or p.stat().st_mtime_ns > old_object.stat().st_mtime_ns
                                           for p in relevant)):
            keep.append(command)
            continue
        assert info["link"].count(output) == 1
        info["link"][info["link"].index(output)] = str(old_object)
        reused[source] = {"object": str(old_object), "sha256": digest(old_object)}
    info["compiles"] = keep
    info["reused_objects"] = reused
    info["previous_binary_sha256"] = prior["binary_sha256"]
    info["previous_manifest"] = str(manifest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=ROOT / "build/linux-prefix-cuda-release")
    parser.add_argument("--out", type=Path, required=True, help="nouveau répertoire privé sous /tmp")
    parser.add_argument("--registry", action="store_true", help="ajoute le registre B2 et son test matériel")
    parser.add_argument("--fixture", type=Path, help="module candidat à charger (recompile aussi backend_fixture.cpp)")
    parser.add_argument("--tfix-model-dir", type=Path, help="inclut le test TemporalFix du modèle S3")
    parser.add_argument("--reuse-manifest", type=Path, help="ancien mini-relink privé à réparer sans écraser ni recompilation inutile")
    parser.add_argument("--execute", action="store_true", help="compile les TU ciblées et relie, aucun GPU")
    args = parser.parse_args()
    build, out = args.build.resolve(), args.out.resolve()
    assert out.is_relative_to(Path("/tmp")) and out != Path("/tmp") and not out.exists()
    fixture = args.fixture.resolve() if args.fixture else None
    tfix = args.tfix_model_dir.resolve() if args.tfix_model_dir else None
    if tfix is not None and (not args.registry or not fixture):
        parser.error("--tfix-model-dir exige --registry et --fixture")
    info = plan(build, out, args.registry, fixture, tfix)
    if args.reuse_manifest:
        reuse_compiles(info, args.reuse_manifest.resolve(strict=True))
    if not args.execute:
        print(json.dumps(info, indent=2))
        return
    assert shutil.disk_usage(out.parent).free >= max(2 * info["estimated_bytes"], 512 * 1024 * 1024)
    out.mkdir(mode=0o700)
    for command in info["compiles"]:
        subprocess.run(command, cwd=build, check=True)
    subprocess.run(info["link"], cwd=build, check=True)
    assert digest(Path(info["fixture"])) == info["fixture_sha256"], "module fixture muté"
    info["binary_sha256"] = digest(Path(info["binary"]))
    (out / "qualification.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps({k: info[k] for k in ("binary", "binary_sha256", "fixture", "fixture_sha256", "cache")}, indent=2))


if __name__ == "__main__":
    main()
