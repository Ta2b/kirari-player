#!/usr/bin/env python3
"""Compare le StableHLO soumis à PJRT aux instructions du HLO optimisé par XLA.

Le dossier de cache ZML (ou son banc modeles.py) contient les .pjrt CUDA déjà compilés.
--extraire-hlo écrit leur HloModuleProto optimisé, avec poids et configurations, sans utiliser le GPU.
--cuobjdump désassemble hors ligne les CUBIN des CustomKernelThunk de l'ENTRY HLO CUDA et compte
les instructions HMMA par symbole. Les noyaux des bibliothèques et des thunks imbriqués sont hors champ.
Les dumps texte XLA créés avec --xla_dump_hlo_as_text sont également acceptés.
Le décompte est statique : chaque instruction dans les calculs du module compte une fois.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile


MLIR_OP = re.compile(r'^\s*(?:%[\w.$:#-]+(?:\s*,\s*%[\w.$:#-]+)*\s*=\s*)?"?(?:stablehlo|mhlo)\.([\w]+)\b')
MLIR_TARGET = re.compile(r'\bcall_target_name\s*=\s*"([^"]+)"|\bcustom_call\s+@(?:"([^"]+)"|([\w.$-]+))')
HLO_OP = re.compile(r'^\s*(?:ROOT\s+)?%?[\w.$-]+\s*=\s*.+?\s+([a-z][\w-]*)\(')
HLO_TARGET = re.compile(r'\bcustom_call_target="([^"]+)"')
HLO_KIND = re.compile(r'\bkind=(\w+)')
HLO_EMITTER = re.compile(r'"kind"\s*:\s*"([^"]+)"')
UNKNOWN = "<cible inconnue>"
PJRT_NAME = re.compile(r'^(.+)\.([a-f\d]{16})\.(\d+)\.pjrt$')
SASS_FUNCTION = re.compile(r'^\s*Function\s*:\s*(\S+)\s*$')
SASS_HMMA = re.compile(r'^\s*/\*[a-fA-F0-9]+\*/\s+(?:@!?\w+\s+)?(HMMA(?:\.[A-Z0-9_]+)*)\b')


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_source(path):
    ops, calls = Counter(), Counter()
    pending = False
    with path.open(encoding="utf-8") as lines:
        for line in lines:
            if line.lstrip().startswith("//"):
                continue
            op = MLIR_OP.match(line)
            if op:
                if pending:
                    calls[UNKNOWN] += 1
                name = op[1]
                ops[name] += 1
                pending = name == "custom_call"
            if pending and (target := MLIR_TARGET.search(line)):
                calls[next(name for name in target.groups() if name is not None)] += 1
                pending = False
    if pending:
        calls[UNKNOWN] += 1
    if not ops:
        raise ValueError(f"{path} ne contient aucune instruction StableHLO reconnue")
    return ops, calls


def count_providers(calls, fusions):
    providers = Counter()
    for tag, count in (calls + fusions).items():
        # cuDNN peut apparaître comme custom-call ou comme émetteur de fusion XLA.
        for token, name in (("cudnn", "cuDNN"), ("cublas", "cuBLAS"), ("hipblas", "hipBLAS"),
                            ("rocblas", "rocBLAS"), ("miopen", "MIOpen"), ("onednn", "oneDNN"),
                            ("onemkl", "oneMKL"), ("triton", "Triton")):
            if token in tag.lower():
                providers[name] += count
                break
    return providers


def read_optimized(path):
    calls, fusions = Counter(), Counter()
    instructions = 0
    with path.open(encoding="utf-8") as lines:
        if not lines.readline().startswith("HloModule "):
            raise ValueError(f"{path} ne commence pas par HloModule")
        for line in lines:
            op = HLO_OP.match(line)
            if not op:
                continue
            instructions += 1
            if op[1] == "custom-call":
                target = HLO_TARGET.search(line)
                tag = target[1] if target else UNKNOWN
                calls[tag] += 1
            elif op[1] == "fusion":
                emitter = HLO_EMITTER.search(line.partition("backend_config=")[2])
                kind = HLO_KIND.search(line)
                tag = emitter[1] if emitter else (kind[1] if kind else UNKNOWN)
                fusions[tag] += 1
    if not instructions:
        raise ValueError(f"{path} ne contient aucune instruction HLO reconnue")
    return calls, fusions


def paired_source(hlo):
    # Le préfixe du dossier MLIR est celui du fichier de dump, avant la plateforme.
    # Kirari et plusieurs de ses compilations peuvent cohabiter sous un même xla_dump_to.
    for directory in sorted(hlo.parent.iterdir(), key=lambda p: len(p.name), reverse=True):
        candidate = directory / "module.mlir"
        if hlo.name.startswith(directory.name + ".") and candidate.is_file():
            return candidate
    raise ValueError(f"source absente pour {hlo} ; fournir le StableHLO de cette compilation avec --source")


def inspect_cache(path, source, destination):
    import pjrt_hlo

    match = PJRT_NAME.fullmatch(path.name)
    if not match:
        raise ValueError(f"{path} ne porte pas l’empreinte FNV-1a du StableHLO de Kirari")
    source = source or path.with_name(match[1])
    # network.cpp nomme l'exécutable par l'empreinte du programme transmis à PJRT.
    fnv = 0xcbf29ce484222325
    with source.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            for byte in chunk:
                fnv = ((fnv ^ byte) * 0x100000001b3) & 0xffffffffffffffff
    if f'{fnv:016x}' != match[2]:
        raise ValueError(f"{source} ne correspond pas au programme compilé dans {path}")
    module = pjrt_hlo.extract(path)
    calls, fusions = Counter(), Counter()
    count = 0
    for opcode, target, kind, config in pjrt_hlo.instructions(module):
        count += 1
        if opcode == "custom-call":
            calls[target or UNKNOWN] += 1
        elif opcode == "fusion":
            emitter = HLO_EMITTER.search(config.decode(errors="replace"))
            fusions[emitter[1] if emitter else (kind or UNKNOWN)] += 1
    if not count:
        raise ValueError(f"HLO optimisé vide dans {path}")
    name = f"{path}#xla.HloModuleProto"
    if destination:
        destination.mkdir(parents=True, exist_ok=True)
        output = destination / (path.name + ".hlo.pb")
        output.write_bytes(module)
        name = str(output)
    details = {"hlo": name, "hlo_sha256": hashlib.sha256(module).hexdigest(),
               "pjrt": str(path), "pjrt_sha256": digest(path), "hlo_instructions": count}
    return source, calls, fusions, details


def audit_cuda_cubins(path, cuobjdump):
    import pjrt_hlo

    kernels = []
    disassembled = {}
    with tempfile.TemporaryDirectory() as directory:
        binary = Path(directory) / "kernel.cubin"
        for thunk, symbol, cubin in pjrt_hlo.cuda_cubins(path):
            sha = hashlib.sha256(cubin).hexdigest()
            if sha not in disassembled:
                binary.write_bytes(cubin)
                result = subprocess.run([cuobjdump, "--dump-sass", binary], capture_output=True, text=True)
                if result.returncode:
                    raise ValueError(f"cuobjdump a échoué pour {thunk} ({sha}) : {result.stderr.strip()}")
                functions = {}
                counts = None
                for line in result.stdout.splitlines():
                    if function := SASS_FUNCTION.match(line):
                        counts = functions.setdefault(function[1], Counter())
                    elif counts is not None and (instruction := SASS_HMMA.match(line)):
                        counts[instruction[1]] += 1
                disassembled[sha] = functions
            functions = disassembled[sha]
            if symbol not in functions:
                raise ValueError(f"le CUBIN {sha} ne contient pas le symbole annoncé {symbol!r}")
            kernels.append({"thunk": thunk, "symbol": symbol, "cubin_sha256": sha,
                            "hmma": functions[symbol]})
    return kernels


def audit(source, optimized, destination=None, cuobjdump=None):
    if optimized.suffix == ".pjrt":
        source, hlo_custom, fusions, details = inspect_cache(optimized, source, destination)
        if cuobjdump:
            details["cuda_entry_custom_kernels"] = audit_cuda_cubins(optimized, cuobjdump)
    else:
        if cuobjdump:
            raise ValueError(f"--cuobjdump nécessite un exécutable .pjrt CUDA pour {optimized}")
        source = source or paired_source(optimized)
        hlo_custom, fusions = read_optimized(optimized)
        details = {"hlo": str(optimized), "hlo_sha256": digest(optimized)}
    ops, custom = read_source(source)
    return {
        "source": str(source), "source_sha256": digest(source),
        **details,
        "stablehlo_ops": ops, "stablehlo_custom_calls": custom,
        "hlo_custom_calls": hlo_custom, "hlo_fusions": fusions,
        "hlo_providers": count_providers(hlo_custom, fusions),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dumps", type=Path, nargs="+", help="banc, cache CUDA .pjrt, ou dump XLA *after_optimizations.txt")
    parser.add_argument("--source", type=Path, help="fichier StableHLO associé à un seul HLO optimisé")
    parser.add_argument("--extraire-hlo", type=Path, metavar="DOSSIER", help="écrire les HloModuleProto des .pjrt")
    parser.add_argument("--cuobjdump", metavar="EXÉCUTABLE", help="compter les instructions HMMA du code CUDA embarqué")
    parser.add_argument("--json", action="store_true", help="résultats détaillés avec empreintes SHA-256")
    parser.add_argument("--exiger-source-sans-appel", action="store_true",
                        help="sortir avec le code 1 si le StableHLO contient un custom_call")
    args = parser.parse_args()
    files = []
    for path in args.dumps:
        if path.is_dir():
            bench = path / "profil" / ".cache" / "kirari" / "engines" / "zml"
            cache = bench if bench.is_dir() else path
            found = sorted((*path.glob("*after_optimizations.txt"), *cache.glob("*.pjrt")))
            if not found:
                parser.error(f"aucun HLO optimisé dans {path}")
            files.extend(found)
        elif path.name.endswith(("after_optimizations.txt", ".pjrt")) and path.is_file():
            files.append(path)
        else:
            parser.error(f"dump optimisé attendu pour {path}")
    if args.source and len(files) != 1:
        parser.error("--source s'applique à un seul HLO optimisé")
    try:
        reports = [audit(args.source, path, args.extraire_hlo, args.cuobjdump) for path in files]
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(reports, indent=2, sort_keys=True, ensure_ascii=False))
    else:
        for report in reports:
            print(report["hlo"])
            print("  Source", report["source"])
            for key, label in (("stablehlo_custom_calls", "custom_call source"), ("hlo_custom_calls", "custom-call HLO"),
                               ("hlo_fusions", "fusions HLO"), ("hlo_providers", "cibles reconnues dans le HLO")):
                counts = report[key]
                detail = ", ".join(f"{name} × {count}" for name, count in sorted(counts.items()))
                print(f"  {sum(counts.values()):3d} {label}" + (f" ({detail})" if detail else ""))
            if "cuda_entry_custom_kernels" in report:
                kernels = report["cuda_entry_custom_kernels"]
                print(f"  {len(kernels):3d} thunks CUDA directement porteurs de CUBIN dans l'ENTRY HLO")
                for kernel in kernels:
                    if kernel["hmma"]:
                        detail = ", ".join(f"{op} × {count}" for op, count in sorted(kernel["hmma"].items()))
                        print(f"      {kernel['thunk']} ({kernel['symbol']})  {detail}")
    return int(args.exiger_source_sans_appel and any(r["stablehlo_custom_calls"] for r in reports))


if __name__ == "__main__":
    sys.exit(main())
