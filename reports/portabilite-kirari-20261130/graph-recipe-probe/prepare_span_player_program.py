#!/usr/bin/env python3
"""Construit les plages Vulkan du graphe SPAN et ses deux raccords au lecteur."""

import argparse
import json
from pathlib import Path
import struct
import subprocess

from build_span_replay_mlir import TOOLS, sha
from span_vertical_recipe import require


HERE = Path(__file__).resolve().parent
ALIGNMENT = 256


def make_program(fixture, receipt, body):
    require(receipt['shape_rgb'] == [1, 3, 2160, 3840] and receipt['shape_internal'] == [540, 960],
            'Le raccord vise l’entrée SPAN 1080p et la sortie 4K')
    require(receipt['source_capture'] and len(receipt['source_capture']['node_order']) == 125,
            'Plan dérivé de la capture CUDA requis')
    require(all(sha(fixture / name) == digest for name, digest in receipt['files'].items()),
            'Données du graphe différentes')
    lines = (fixture / 'replay.txt').read_text().splitlines()
    require(lines.pop(0) == 'span-bands-f32 960 540', 'Plan SPAN non reconnu')
    scratch, blobs, dispatches = {}, {}, []
    position = 0
    for line in lines:
        kind, *fields = line.split()
        if kind == 'view':
            name, size, path = fields
            size = int(size)
            require(name not in scratch and name not in blobs and size > 0 and size % 4 == 0,
                    'Vue SPAN non valide')
            if name in ('X', 'Y') or path == '-':
                scratch[name] = {'offset': position, 'bytes': size}
                position = (position + size + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT
            else:
                data = fixture / path
                require(path in receipt['files'] and data.stat().st_size == size, f'Poids ou paramètres {name}')
                blobs[name] = {'file': path, 'bytes': size, 'sha256': receipt['files'][path]}
        else:
            require(kind == 'dispatch' and len(fields) == 10, 'Dispatch mal formé')
            gx, gy, *names = fields
            require(all(name in scratch or name in blobs for name in names), 'Liaison inconnue')
            config = (fixture / blobs[names[-1]]['file']).read_bytes()
            op, start, end, _, outputs, _ = struct.unpack_from('<6I', config)
            require(len(config) == (32 if body == 'mlir' else 24) and 0 <= start < end <= 540
                    and op <= 6 and 0 < outputs <= 64, 'Paramètres SPAN invalides')
            dispatches.append({'pipeline': f'span_replay_{body}', 'groups': [int(gx), int(gy), 1],
                               'bindings': names, 'push': [960, 540] if body == 'glsl' else []})
    require(len(dispatches) == receipt['vulkan_dispatches'] == 177, 'Corps SPAN incomplet')
    io = {'external-in': 3 * 1080 * 1920 * 2, 'external-out': 3 * 2160 * 3840 * 2}
    require(scratch['X']['bytes'] == io['external-in'] * 2 and scratch['Y']['bytes'] == io['external-out'] * 2,
            'Interface externe FP16 incompatible')

    def bridge(pipeline, external, internal, bindings):
        elements = io[external] // 2
        groups = (elements + 255) // 256
        gx = min(groups, 32768)
        return {'pipeline': pipeline, 'groups': [gx, (groups + gx - 1) // gx, 1],
                'bindings': bindings, 'push': [elements] if body == 'glsl' else [], 'range': scratch[internal]}

    return {'model_sha256': receipt['model_sha256'], 'fixture_sha256': sha(fixture / 'fixture.json'),
            'source_capture': receipt['source_capture'], 'io': io, 'arena_bytes': position,
            'scratch': scratch, 'blobs': blobs, 'dispatches': [
                bridge('span_io_widen', 'external-in', 'X', ['external-in', 'X']),
                *dispatches,
                bridge('span_io_round', 'external-out', 'Y', ['Y', 'external-out']),
            ]}


def build_mlir_bridge(out, name, count):
    source_type, target_type = ('f16', 'f32') if name == 'widen' else ('f32', 'f16')
    operation = 'extf' if name == 'widen' else 'truncf'
    vce = '#spirv.vce<v1.3, [Shader, Float16, StorageBuffer16BitAccess], [SPV_KHR_16bit_storage]>'
    source = out / f'span_io_{name}.mlir'
    source.write_text(f'''!input = memref<?x{source_type}, #spirv.storage_class<StorageBuffer>>
!output = memref<?x{target_type}, #spirv.storage_class<StorageBuffer>>
module attributes {{gpu.container_module, spirv.target_env = #spirv.target_env<{vce}, #spirv.resource_limits<>>}} {{
  gpu.module @bridge {{
    gpu.func @main(%input: !input, %output: !output) kernel
      attributes {{spirv.entry_point_abi = #spirv.entry_point_abi<workgroup_size = [256,1,1]>}} {{
      %block_size = arith.constant 256 : index
      %count = arith.constant {count} : index
      %bx = gpu.block_id x
      %by = gpu.block_id y
      %width = gpu.grid_dim x
      %tx = gpu.thread_id x
      %row = arith.muli %by, %width : index
      %group = arith.addi %row, %bx : index
      %start = arith.muli %group, %block_size : index
      %index = arith.addi %start, %tx : index
      %valid = arith.cmpi ult, %index, %count : index
      scf.if %valid {{
        %original = memref.load %input[%index] : !input
        %converted = arith.{operation} %original : {source_type} to {target_type}
        memref.store %converted, %output[%index] : !output
      }}
      gpu.return
    }}
  }}
}}
''')
    container = source.with_suffix('.container.mlir')
    subprocess.run([TOOLS / 'mlir-opt', source, '--verify-each', '--canonicalize', '--convert-gpu-to-spirv',
                    '--spirv-lower-abi-attrs', '-o', container], check=True, timeout=30)
    text = container.read_text()
    fragment = text[text.index('  spirv.module'):text.index('  gpu.module')].strip()
    token = 'Logical GLSL450 {'
    require(fragment.count(token) == 1, 'Module de conversion SPIR-V inattendu')
    dialect = source.with_suffix('.spirv.mlir')
    dialect.write_text(fragment.replace(token, f'Logical GLSL450 requires {vce} {{', 1) + '\n')
    subprocess.run([TOOLS / 'mlir-translate', '--no-implicit-module', '--serialize-spirv', dialect, '-o',
                    source.with_suffix('.spv')], check=True, timeout=30)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('fixture', type=Path)
    cli.add_argument('out', type=Path)
    cli.add_argument('--body', choices=('glsl', 'mlir'), default='glsl')
    args = cli.parse_args()
    program = make_program(args.fixture, json.loads((args.fixture / 'fixture.json').read_text()), args.body)
    args.out.mkdir()
    for name, defines in [('widen', []), ('round', ['-DSPAN_OUTPUT_HALF=1'])]:
        path = args.out / f'span_io_{name}.spv'
        if args.body == 'mlir':
            external = 'external-in' if name == 'widen' else 'external-out'
            build_mlir_bridge(args.out, name, program['io'][external] // 2)
        else:
            subprocess.run(['glslangValidator', '-V', '--target-env', 'vulkan1.2', *defines,
                            HERE / 'span_player_io.comp', '-o', path], check=True, timeout=30)
        subprocess.run(['spirv-val', '--target-env', 'vulkan1.3', path], check=True, timeout=15)
        program[f'{name}_sha256'] = sha(path)
    (args.out / 'program.json').write_text(json.dumps(program, indent=2, ensure_ascii=False) + '\n')
    print(f'{len(program["dispatches"])} dispatchs, arène {program["arena_bytes"]} octets')


if __name__ == '__main__':
    main()
