#!/usr/bin/env python3
"""Vérifie les TU C++ du patch candidat, sans modifier l'arbre RC11 ni lancer nvcc/GPU."""
import json
from pathlib import Path
import shlex
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
UP = ROOT / 'build/chantier-nvidia/upgrade-11.5-20261130'
BASE = UP / 'rc115-stack-only-candidate'
BUILD = UP / 'build'
OVERLAY = HERE / 'candidate'
commands = json.loads((BUILD / 'compile_commands.json').read_text())
FILES = (
    'src/prepare/builder.cpp', 'src/prepare/trtexec_command.cpp', 'src/prepare/gmfss_fused.cpp',
    'src/gpu/cuda/backend/gmfss_fused_engine.cpp', 'src/gpu/cuda/backend/tensorrt_gmfss_fused.cpp',
    'src/gpu/cuda/backend/gmfss_split_guard.cpp', 'tests/unit/prepare/builder_certified_test.cpp',
)


def main():
    for rel in FILES:
        guard = rel.endswith('gmfss_split_guard.cpp')
        exemplar = rel.replace('gmfss_split_guard.cpp', 'gmfss_fused_engine.cpp')
        c = next(r for r in commands if r['file'].endswith('/' + exemplar))
        args = shlex.split(c['command'])
        output = args.index('-o')
        del args[output:output + 2]
        source = args.index('-c')
        args[source:source + 2] = ['-fsyntax-only', str(OVERLAY / rel)]
        args[1:1] = ['-I' + str(OVERLAY / 'src'), '-I' + str(BASE / 'src'), '-Werror']
        if rel.startswith('tests/'):
            args[1:1] = ['-I' + str(BASE / Path(rel).parent)]
        if guard:
            args[1:1] = [f'-DKIRARI_GMFSS_SPLIT_ORACLE_PATH="{HERE / "oracle-sparse-v1/oracle.deflate"}"',
                         f'-DKIRARI_GMFSS_SPLIT_BOUNDS_HEADER="{HERE / "syntax-bounds.h"}"']
        print(rel, flush=True)
        subprocess.run(args, cwd=c['directory'], check=True)
    print('Tous les fichiers C++ candidats passent -fsyntax-only -Werror', flush=True)


if __name__ == '__main__':
    main()
