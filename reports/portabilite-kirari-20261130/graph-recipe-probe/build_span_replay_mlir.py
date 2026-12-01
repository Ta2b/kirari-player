#!/usr/bin/env python3
"""Compile le graphe SPAN FP32 et vérifie l'interface du shader obtenu."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TOOLS = ROOT / 'build/chantier-nvidia/portable-toolchains-v1/llvm23/bin'
SOURCE = HERE / 'span_replay.mlir'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir()
    container, dialect, binary = (out / name for name in ('span.container.mlir', 'span.spirv.mlir', 'span_replay.spv'))
    commands = [
        [TOOLS / 'mlir-opt', SOURCE, '--verify-each', '--canonicalize', '--convert-gpu-to-spirv',
         '--spirv-lower-abi-attrs', '-o', container],
        [TOOLS / 'mlir-translate', '--no-implicit-module', '--serialize-spirv', dialect, '-o', binary],
        ['spirv-val', '--target-env', 'vulkan1.3', binary],
    ]
    subprocess.run(commands[0], check=True, timeout=30)
    text = container.read_text()
    fragment = text[text.index('  spirv.module'):text.index('  gpu.module')].strip()
    token = 'Logical GLSL450 {'
    if fragment.count(token) != 1:
        raise ValueError('Module SPIR-V de calcul inattendu')
    dialect.write_text(fragment.replace(token, 'Logical GLSL450 requires #spirv.vce<v1.3, [Shader], []> {', 1) + '\n')
    for command in commands[1:]:
        subprocess.run(command, check=True, timeout=30)
    disassembled = subprocess.check_output(['spirv-dis', binary], text=True, timeout=15)
    if (sorted(map(int, re.findall(r'\bBinding (\d+)', disassembled))) != list(range(8))
            or 'OpEntryPoint GLCompute %main "main"' not in disassembled
            or 'OpExecutionMode %main LocalSize 64 1 1' not in disassembled
            or ' Fma ' not in disassembled or ' Tanh ' not in disassembled):
        raise ValueError('Interface et calcul du shader incompatibles')
    (out / 'receipt.json').write_text(json.dumps({
        'source_sha256': sha(SOURCE), 'spirv_sha256': sha(binary), 'bindings': list(range(8)),
        'local_size': [64, 1, 1], 'parameter_words': 8, 'commands': [[str(arg) for arg in cmd] for cmd in commands],
    }, indent=2) + '\n')


if __name__ == '__main__':
    main()
