#!/usr/bin/env python3
"""Reconstruit les recettes CUDA SPAN et RIFE dans le backend Vulkan privé de Kirari."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from prepare_span_replay_gpu import capture_plan
from span_replay_oracle import digest, require


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORK = ROOT / 'build/chantier-nvidia/graph-recipe-probe'
PRODUCTION = WORK / 'production-v2'
MODEL_CATALOG = HERE.parent / 'port-chaine-nvidia/span/span-convolutions.json'
RIFE_GENERATOR = HERE / 'rife-replay/capture-order-v1/generate.py'


def load(path):
    return json.loads(path.read_text())


def run(*args, timeout=40):
    subprocess.run(args, check=True, timeout=timeout)


def convert(out, fixture, recipe, trace, *, build):
    receipt = load(fixture / 'fixture.json')
    model, = (item for item in load(MODEL_CATALOG)['models'].values()
              if item['sha256'] == receipt['model_sha256'])
    stages, capture = capture_plan(recipe, trace, model, 540, 960, 128)
    require(capture == receipt['source_capture'], 'Fixture SPAN issue d’une autre capture')

    out.mkdir()
    span = out / 'span'
    run(sys.executable, '-B', HERE / 'prepare_span_player_program.py', fixture, span)
    shader = span / 'span_replay_glsl.spv'
    run('glslangValidator', '-V', '--target-env', 'vulkan1.2', '-Os', HERE / 'span_replay.comp', '-o', shader)
    run('spirv-val', '--target-env', 'vulkan1.2', shader)
    program = span / 'program.json'
    require(load(program)['source_capture'] == capture, 'Ordre de rejeu SPAN modifié')

    rife = out / 'rife'
    build_flag = ['--build'] if build else []
    run(sys.executable, '-B', RIFE_GENERATOR, '--out', rife, *build_flag, timeout=180)
    rife_report = load(rife / 'generation.json')
    require(rife_report['trace_sha256'] == capture['trace_sha256'], 'SPAN et RIFE proviennent de captures différentes')
    report = {
        'version': 1,
        'scope': 'SPAN Balanced 1080p vers 4K et RIFE 4.25 B2 sur Kirari RC11 privé',
        'span': {
            'model_sha256': model['sha256'],
            'trace_sha256': capture['trace_sha256'],
            'source_nodes': len(stages),
            'target_dispatches': len(load(program)['dispatches']),
            'lowering': 'GLSL scalaire FP32 par bandes, ponts FP16',
            'program_sha256': digest(program),
            'shader_sha256': digest(shader),
        },
        'rife': {
            'trace_sha256': rife_report['trace_sha256'],
            'source_nodes': rife_report['capture_nodes'],
            'lowering': 'corps ONNX abaissés par Vulkan Kirari et regroupés selon la capture',
            'schedules': sorted(rife_report['schedules']),
            'warm_b2': rife_report['warm_first_block_2'],
            'generated_sha256': rife_report['generated_sha256'],
        },
    }
    if build:
        module = out / 'player'
        run(sys.executable, '-B', HERE / 'link_span_player.py', fixture, program, shader, rife, module, timeout=180)
        report['module'] = load(module / 'receipt.json')['module_sha256']
    (out / 'conversion.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--build', action='store_true', help='lier aussi le module Vulkan du lecteur RC11')
    parser.add_argument('--span-fixture', type=Path, default=WORK / 'span-vulkan-replay-v1/auto-full-b128')
    parser.add_argument('--span-recipe', type=Path, default=PRODUCTION / 'span-c64-vertical-recipe.json')
    parser.add_argument('--span-trace', type=Path, default=PRODUCTION / 'captures.ndjson')
    args = parser.parse_args()
    convert(args.out.resolve(), args.span_fixture.resolve(), args.span_recipe.resolve(),
            args.span_trace.resolve(), build=args.build)
