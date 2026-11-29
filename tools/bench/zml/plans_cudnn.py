#!/usr/bin/env python3
"""Isole les choix cuDNN d'un cache d'autotuning XLA et compare les convolutions PJRT CUDA hors GPU.

Sélection : lire le fichier binaire produit par --xla_gpu_dump_autotune_results_to.
Le mode moderne conserve les entrées de backend CUDNN et leur AlgoProto, le mode
historique les résultats portant cet AlgoProto. Sur un réseau comportant des dots
cuDNN, leurs choix sont conservés également. Les clés et les choix restent intacts.

Comparaison : les deux exécutables du même réseau doivent conserver les noms HLO et
les descripteurs des convolutions. Le succès exige le même plan complet pour chacune.
Une égalité de plans ne prouve pas à elle seule une lecture du cache XLA.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from pjrt_hlo import executable_fields, fields


def length(value):
    out = bytearray()
    while value >= 128:
        out.append((value & 127) | 128)
        value >>= 7
    out.append(value)
    return bytes(out)


def write_field(key, value):
    if isinstance(value, int):
        return length(key << 3) + length(value)
    return length(key << 3 | 2) + length(len(value)) + bytes(value)


def selected_modern(entry):
    # xla.autotuner.AutotuneEntry.value → optimal_config → backend et backend_config.
    info = dict(fields(entry))
    key = dict(fields(info[1]))
    target = dict(fields(key[1]))
    if not target.get(1) or not target.get(3):
        raise ValueError("clé XLA sans appareil ou empreinte HLO")
    optimal = dict(fields(dict(fields(info[2]))[1]))
    if optimal.get(1) != 1:  # xla.autotuner.Backend.CUDNN
        return False
    if 4 not in dict(fields(optimal[2])):  # BackendConfig.algorithm
        raise ValueError("entrée cuDNN dépourvue d'AlgorithmProto")
    return True


def selected_legacy(entry):
    # xla.AutotuneResults.Entry → result → algorithm. LegacyCache::GetAutotuneResult
    # réserve ce oneof au backend CUDNN dans cette version de XLA.
    info = dict(fields(entry))
    if not info.get(1) or not info.get(2):
        raise ValueError("entrée historique sans appareil ou description HLO")
    return 16 in dict(fields(info[3]))


def select_cache(source, output):
    chunks = list(fields(source.read_bytes()))
    legacy = any(key == 1 and isinstance(value, int) for key, value in chunks)
    entries_tag = 4 if legacy else 3
    keep = selected_legacy if legacy else selected_modern
    headers = (1,) if legacy else (1, 2)
    result = bytearray()
    total = retained = 0
    for key, value in chunks:
        if key == entries_tag:
            if isinstance(value, int):
                raise ValueError("entrée de cache XLA invalide")
            total += 1
            if not keep(value):
                continue
            retained += 1
        elif key not in headers or isinstance(value, int) != legacy:
            raise ValueError("schéma de cache XLA binaire non reconnu")
        result.extend(write_field(key, value))
    if not retained:
        raise ValueError(f"{total} entrées inspectées, aucun AlgorithmProto cuDNN")
    # Une graine de référence peut servir à plusieurs mesures. Éviter de l'écraser.
    with output.open("xb") as stream:
        stream.write(result)
    print(f"{retained}/{total} entrées cuDNN écrites dans {output} (format {'historique' if legacy else 'moderne'})")


def pjrt_path(path):
    if path.is_file():
        return path
    matches = list(path.rglob("*.pjrt"))
    if len(matches) != 1:
        raise ValueError(f"{path} doit désigner un fichier .pjrt ou un profil contenant un seul exécutable")
    return matches[0]


def plain_fields(data, excluded=()):
    return tuple(sorted((key, value if isinstance(value, int) else bytes(value))
                        for key, value in fields(data) if key not in excluded))


def convolution_plans(path):
    plans = {}
    cuda = False
    for tag, message in executable_fields(pjrt_path(path)):
        if tag == 6:
            cuda = any(key == 1 for key, _ in fields(message))
        if tag != 13:
            continue
        thunk = dict(fields(message))
        if any(key in thunk for key in (2, 6, 7)):
            raise ValueError("exécutable à thunks imbriqués : la couverture complète de ce réseau doit être vérifiée séparément")
        if 25 not in thunk:
            continue
        name = bytes(dict(fields(thunk[1]))[1]).decode()
        if name in plans:
            raise ValueError(f"nom de convolution ambigu dans l'exécutable : {name}")
        # GpuConvDescriptorProto dans le véritable ConvolutionThunk : ne pas confondre
        # les formes du réseau avec la taille de scratch, qui dépend du plan.
        descriptor = dict(fields(thunk[25]))[1]
        config = dict(fields(descriptor))[2]
        algorithm = dict(fields(config))[6]
        knobs = {}
        for key, raw in fields(algorithm):
            if key == 4:
                item = dict(fields(raw))
                knobs[item.get(1, 0)] = item.get(2, 0)
        signature = (plain_fields(descriptor, (2, 6)), plain_fields(config, (6,)))
        plan = (plain_fields(algorithm, (4,)), tuple(sorted(knobs.items())))
        plans[name] = (signature, plan)
    if not cuda or not plans:
        raise ValueError(f"{path} ne contient pas de convolutions PJRT CUDA auditables")
    return plans


def compare(reference, candidate, expected):
    a, b = convolution_plans(reference), convolution_plans(candidate)
    if expected is not None and (len(a) != expected or len(b) != expected):
        raise ValueError(f"{expected} convolutions attendues, {len(a)} et {len(b)} trouvées")
    rows = []
    for name in dict.fromkeys((*a, *b)):
        if name not in a:
            status = "ajoutée"
        elif name not in b:
            status = "absente"
        elif a[name][0] != b[name][0]:
            status = "descripteur différent"
        else:
            status = "identique" if a[name][1] == b[name][1] else "plan différent"
        rows.append({"convolution": name, "statut": status})
    counts = Counter(row["statut"] for row in rows)
    print(json.dumps({"reference": len(a), "candidat": len(b), "effectifs": counts,
                      "convolutions": rows}, ensure_ascii=False, indent=2))
    return counts["identique"] == len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="action", required=True)
    split = sub.add_parser("extraire", help="écrire la graine cuDNN seule dans un nouveau fichier .pb")
    split.add_argument("source", type=Path)
    split.add_argument("sortie", type=Path)
    check = sub.add_parser("comparer", help="comparer les AlgorithmProto complets par convolution")
    check.add_argument("reference", type=Path)
    check.add_argument("candidat", type=Path)
    check.add_argument("--attendre", type=int, help="nombre exact de convolutions dans les deux exécutables")
    args = parser.parse_args()
    if args.action == "extraire":
        select_cache(args.source, args.sortie)
        return 0
    return 0 if compare(args.reference, args.candidat, args.attendre) else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, KeyError, ValueError, TypeError) as error:
        sys.exit(f"plans cuDNN : {error}")
