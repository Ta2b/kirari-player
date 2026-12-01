"""Compile a GLSL and Slang conversion backend for the audited ONNX operators."""

import argparse
import json
import re
import subprocess
from pathlib import Path

from extrait_convolutions import INVENTORY
from inventaire_convolutions import HERE, ROOT, sha


SHADERS = HERE / 'shaders'
SLANG = ROOT / 'build/rd-slang/usr/bin/slangc'
EXTRACTION = HERE / 'extraction-onnx-v1.json'


def sizes(input_size, kernel, stride, dilation, pads, auto_pad, transposed):
    span = dilation * (kernel - 1) + 1
    before, after = pads
    if auto_pad == 'VALID':
        before, after = 0, 0
    if auto_pad in ('SAME_UPPER', 'SAME_LOWER'):
        if transposed:
            target = input_size * stride
            available = (input_size - 1) * stride + span
            padding = available - target
        else:
            target = (input_size + stride - 1) // stride
            padding = max((target - 1) * stride + span - input_size, 0)
        if padding < 0:
            raise ValueError('Padding automatique négatif')
        before = (padding + int(auto_pad == 'SAME_LOWER')) // 2
        after = padding - before
    if transposed:
        return (input_size - 1) * stride + span - before - after, before
    return (input_size + before + after - span) // stride + 1, before


def route(row, resolved=None):
    attrs = row['attributes']
    if set(attrs) != {'auto_pad', 'dilations', 'group', 'kernel_shape', 'pads', 'strides'}:
        raise ValueError('Attributs hors du contrat commun')
    if attrs['auto_pad'] not in ('NOTSET', 'VALID', 'SAME_UPPER', 'SAME_LOWER'):
        raise ValueError('Mode de padding inconnu')
    weight = row['parameters'][row['weight_name']]
    transposed = row['op'] == 'ConvTranspose'
    if len(weight['shape']) != 4 or row['op'] not in ('Conv', 'ConvTranspose'):
        raise ValueError('Seules les convolutions 2D ONNX sont couvertes')
    first, second, kh, kw = weight['shape']
    groups = attrs['group']
    if groups < 1 or [kh, kw] != attrs['kernel_shape'] or first % groups != 0:
        raise ValueError('Géométrie des groupes incohérente')
    cin = first if transposed else second * groups
    cout = second * groups if transposed else first
    bias = row['inputs'][2]['name'] if len(row['inputs']) > 2 and row['inputs'][2]['name'] else None
    if bias and row['parameters'][bias]['shape'] != [cout]:
        raise ValueError('Taille de biais incohérente')
    dtype = row['outputs'][0].get('dtype', weight['dtype'])
    if dtype not in ('FLOAT', 'FLOAT16'):
        raise ValueError(f'Type de sortie {dtype} hors contrat')
    data = {'op': row['op'], 'layout': 'NCHW', 'weights_layout': 'IOHW' if transposed else 'OIHW',
            'weight': weight, 'bias': row['parameters'][bias] if bias else None, 'shape': row['inputs'][0].get('shape'),
            'output_shape': row['outputs'][0].get('shape'), 'input_channels': cin, 'output_channels': cout,
            'attributes': attrs, 'output_round_half': dtype == 'FLOAT16'}
    if resolved:
        data['shape'] = resolved['input']
        data['output_shape'] = resolved['output']
    shape = data['shape']
    if shape and all(isinstance(d, int) and d > 0 for d in shape):
        data['push_constants'] = push_constants(data, shape)
    return data


def push_constants(config, shape):
    n, cin, h, w = shape
    if cin != config['input_channels'] or min(shape) < 1:
        raise ValueError('Taille de l’entrée incohérente')
    attrs = config['attributes']
    transposed = config['op'] == 'ConvTranspose'
    kh, kw = attrs['kernel_shape']
    sy, sx = attrs['strides']
    dy, dx = attrs['dilations']
    y0, x0, y1, x1 = attrs['pads']
    oh, py = sizes(h, kh, sy, dy, (y0, y1), attrs['auto_pad'], transposed)
    ow, px = sizes(w, kw, sx, dx, (x0, x1), attrs['auto_pad'], transposed)
    cout = config['output_channels']
    if min(oh, ow) <= 0 or max(n * cin * h * w, n * cout * oh * ow) >= 2**31:
        raise ValueError('Dimensions de dispatch invalides')
    expected = config['output_shape']
    if expected and any(isinstance(d, int) and d > 0 and d != v for d, v in zip(expected, (n, cout, oh, ow), strict=True)):
        raise ValueError('La forme de sortie contredit le graphe')
    return [n, cin, h, w, cout, oh, ow, kh, kw, sy, sx, dy, dx, py, px, attrs['group'],
            int(transposed), int(config['bias'] is not None), int(config['output_round_half'])]


def build(out, method, argv):
    binary = out / (method + '.spv')
    command = [*map(str, argv), '-o', str(binary)]
    (out / (method + '.argv.json')).write_text(json.dumps(command, indent=2) + '\n')
    with (out / (method + '.log')).open('wb') as log:
        subprocess.run(command, cwd=SHADERS, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=60)
        subprocess.run(['spirv-val', '--target-env', 'vulkan1.2', str(binary)], stdout=log,
                       stderr=subprocess.STDOUT, check=True, timeout=30)
    disassembly = subprocess.check_output(['spirv-dis', str(binary)], text=True, timeout=30)
    offsets = [(int(member), int(offset)) for member, offset in
               re.findall(r'OpMemberDecorate \S+ (\d+) Offset (\d+)', disassembly)]
    if not all((i, 4 * i) in offsets for i in range(19)):
        raise ValueError(f'ABI des push constants différente : {method}')
    return {'path': str(binary), 'sha256': sha(binary), 'push_constants_bytes': 76, 'spirv_val': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default=HERE / 'shaders-convolution-v1', type=Path)
    parser.add_argument('--shapes', type=Path)
    args = parser.parse_args()
    inv = json.loads(INVENTORY.read_text())
    extracted = json.loads(EXTRACTION.read_text())
    assert extracted['inventory_sha256'] == sha(INVENTORY) and not extracted['failures']
    profiles = {}
    if args.shapes:
        document = json.loads(args.shapes.read_text())
        assert document['inventory_sha256'] == sha(INVENTORY)
        profiles = {key: value for model in document['models'].values() for key, value in model['fixed'].items()}
    routes = {row['id']: route(row, profiles.get(row['id'])) for row in inv['convolutions']}
    assert set(routes) == set(extracted['validated'])
    out = args.out.resolve()
    out.mkdir()
    glsl = build(out, 'glsl', ['glslangValidator', '--target-env', 'vulkan1.2', '-V', 'convolution.comp'])
    slang = build(out, 'slang', [SLANG, 'convolution.slang', '-entry', 'main', '-stage', 'compute', '-target',
                                'spirv', '-profile', 'spirv_1_5', '-emit-spirv-directly', '-O3'])
    receipt = {'source_inventory_sha256': sha(INVENTORY), 'onnx_extraction_sha256': sha(EXTRACTION),
               'shape_profiles_sha256': sha(args.shapes) if args.shapes else None,
               'backends': {'glsl': glsl, 'slang': slang}, 'routes': routes,
               'fixed_launches': sum('push_constants' in row for row in routes.values()),
               'arithmetic': 'Référence NCHW accumulation FP32 et arrondi final, sans qualification numérique ou chrono GPU.'}
    (out / 'receipt.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n')
    print(f'{len(routes)} contrats appariés aux deux shaders SPIR-V, {receipt["fixed_launches"]} formes statiques.')


if __name__ == '__main__':
    main()
