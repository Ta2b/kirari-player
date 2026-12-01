#!/usr/bin/env python3
"""Dérivation CPU du banc NCNN pour les trois nouveaux types du SPAN entier."""

import argparse
import json
from pathlib import Path
import subprocess

from span_full_ncnn_prepare import require, sha


HERE = Path(__file__).resolve().parent
SOURCE = HERE / 'ncnn-mnn/ncnn_vulkan.cpp'
SOURCE_SHA = '1879794c257dc5c1bb1d7fe6f69243145e06f657e6fd3f76c2d4a9a81aa6a994'
SDK = Path('/tmp/kirari-ncnn-mnn.2OnqRB/ncnn-20261020-ubuntu-2404-shared')
LIB_SHA = '32863c60b0778ce4c08a1d7c683a797099907375385619cd392159bf84d9b848'
BEFORE = 'type == "TanH" || type == "Split" || type == "MemoryData",'
AFTER = ('type == "TanH" || type == "Split" || type == "MemoryData" ||\n'
         '            type == "Concat" || type == "PixelShuffle" || type == "Reorg",')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scratch', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    scratch = a.scratch.resolve()
    require(scratch.parent == Path('/dev/shm') and scratch.name.startswith('kirari-portable-span-ncnn-'), 'scratch inattendu')
    require(sha(SOURCE) == SOURCE_SHA and sha(SDK / 'lib/libncnn.so.1') == LIB_SHA, 'banc ou SDK différents')
    code = SOURCE.read_text()
    require(code.count(BEFORE) == 1 and 'if (!layer->support_vulkan)' in code, 'audit source différent')
    revised = scratch / 'ncnn-vulkan-span-full.cpp'
    with revised.open('x') as f:
        f.write(code.replace(BEFORE, AFTER))
    binary = scratch / 'ncnn-vulkan-span-full'
    argv = ['clang++', '-std=c++23', '-O2', '-Wall', '-Wextra', '-Werror', '-isystem', str(SDK / 'include'),
            str(revised), '-L'+str(SDK / 'lib'), '-Wl,-rpath,'+str(SDK / 'lib'), '-lncnn', '-o', str(binary)]
    subprocess.run(argv, check=True, timeout=60)
    # Pas de flag GPU : le banc doit refuser avant la création d'appareil.
    refused = subprocess.run([str(binary)], capture_output=True, text=True, timeout=10)
    require(refused.returncode == 2 and 'usage' in refused.stderr, 'garde CLI GPU inattendue')
    proof = {'base_source_sha256': SOURCE_SHA, 'derived_source_sha256': sha(revised), 'binary_sha256': sha(binary),
             'binary': str(binary), 'sdk_lib_sha256': LIB_SHA, 'argv': argv,
             'allowed_new_types': ['Concat', 'PixelShuffle', 'Reorg'],
             'audit_runtime': 'layer.support_vulkan required before/after load_model; CPU fallback forbidden',
             'no_gpu_flag_exit': refused.returncode, 'scope': 'CPU only, aucun GPU initialisé'}
    with a.out.open('x') as f:
        json.dump(proof, f, indent=2)
        f.write('\n')
    print(json.dumps(proof))


if __name__ == '__main__':
    main()
