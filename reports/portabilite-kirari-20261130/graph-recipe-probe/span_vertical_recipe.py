#!/usr/bin/env python3
"""Reconstruit et vérifie l'ordonnancement du corps SPAN C64 réellement capturé."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

WIDTH, HEIGHT, BAND, CHANNELS, BLOCKS = 960, 540, 128, 64, 8


def require(condition, message):
    if not condition:
        raise ValueError(message)


def recipe(height=HEIGHT, band=BAND, width=WIDTH):
    require(height > 0 and band > 0 and width > 0, 'Dimensions et hauteur de bande strictement positives')
    done = [0] * (1 + 3 * BLOCKS + 1)
    dispatches = []
    for wave, top in enumerate(range(0, height, band)):
        end = min(height, top + band)
        layer = 0

        def advance(radius, quantum):
            nonlocal layer, end
            start = done[layer]
            end = max(start, height if end == height else max(0, end - radius) // quantum * quantum)
            done[layer] = end
            layer += 1
            return start, end

        def emit(operation, rows, reads, writes, *, block=None):
            start, end_row = rows
            if start == end_row:
                return
            is_first = operation == 'conv_1'
            tile = 8 if is_first else 4
            first = start if is_first else start // tile * tile
            dispatches.append({'wave': wave, 'model_block': block, 'op': operation,
                               'rows': list(rows), 'reads': reads, 'writes': writes,
                               'launch': {'grid': [(width + 31) // 32, (end_row - first + tile - 1) // tile, 1],
                                          'block': [128, 1, 1],
                                          'shared_bytes': 36864 if is_first else 29376}})

        emit('conv_1', advance(0, 1), ['input'], ['S0'])
        for block in range(BLOCKS):
            src = 'S0' if block == 0 else 'K1' if block == 1 else f'X{block % 2}'
            dst = 'K1' if block == 0 else f'X{(block + 1) % 2}'
            emit('c1_relu', advance(1, 2), [src], ['T1'], block=block + 1)
            emit('c2_relu', advance(1, 2), ['T1'], ['T2'], block=block + 1)
            rows = advance(1, 2)
            if block == BLOCKS - 1:
                require(advance(0, 1) == rows, 'Fronts porte et concaténation différents')
                emit('c3_gate_cat', rows, ['T2', src, 'S0', 'K1', 'T1'], ['S0'], block=block + 1)
            else:
                emit('c3_gate', rows, ['T2', src], [dst], block=block + 1)
    require(all(row == height for row in done), 'Calcul SPAN incomplet')
    return dispatches


def validate(dispatches, capture):
    nodes = {node['id']: node for node in capture['nodes']}
    require(len(nodes) == len(capture['nodes']) == len(dispatches), 'Nombre de nœuds différent')
    incoming, next_node = set(), {}
    for parent, child, edge_type, from_port, to_port in capture['edges']:
        require(parent in nodes and child in nodes and parent not in next_node and child not in incoming
                and edge_type == from_port == to_port == 0, 'Arête CUDA inattendue')
        next_node[parent] = child
        incoming.add(child)
    roots = set(nodes) - incoming
    require(len(roots) == 1, 'Racine CUDA ambiguë')
    current = roots.pop()
    symbol_patterns = {
        'conv_1': 'span_native::conv_kernel<16, 64, 9, 1,',
        'c1_relu': 'span_native::vertical::convolution<64, false, true, true, false>',
        'c2_relu': 'span_native::vertical::convolution<64, false, true, true, false>',
        'c3_gate': 'span_native::vertical::convolution<64, true, true, true, false>',
        'c3_gate_cat': 'span_native::vertical::gate_cat<64>',
    }
    symbols = sorted({node['symbol'] for node in nodes.values() if node['symbol']})
    names = subprocess.check_output(['c++filt', *symbols], text=True).splitlines()
    demangled = dict(zip(symbols, names, strict=True))
    mapping = []
    for op in dispatches:
        require(current in nodes and current not in mapping, 'Chaîne CUDA incomplète ou cyclique')
        node = nodes[current]
        name = demangled.get(node['symbol'], '')
        require(node['type'] == 'kernel' and node['query_error'] == 0 and node['launch'] == op['launch']
                and symbol_patterns[op['op']] in name, f'Dispatch inattendu {len(mapping)} : {name}')
        mapping.append(current)
        current = next_node.get(current)
    require(current is None, 'Fin de capture inattendue')
    return mapping


def model_operands(model):
    layers = {(item['role'], item['block']): item for item in model['convolutions']}
    require(len(layers) == len(model['convolutions']) == 35, 'Inventaire SPAN incomplet')

    def layer(role, block=None):
        op = layers[role, block]
        return {'op': role, 'node': op['node'], 'corpus_key': op['corpus_key'],
                'weights_sha256': op['weights']['sha256'], 'bias_sha256': op['bias']['sha256']}

    operands = {('conv_1', None): [layer('stem')]}
    for block in range(1, BLOCKS + 1):
        operands['c1_relu', block] = [layer('c1', block)]
        operands['c2_relu', block] = [layer('c2', block)]
        gate = [layer('c3', block), layer('attention', block)]
        if block == BLOCKS:
            operands['c3_gate_cat', block] = [*gate, layer('cat')]
        else:
            operands['c3_gate', block] = gate
    return operands, layer('pixel')


def verify_row_lifetimes(dispatches, height=HEIGHT):
    arena = {name: [None] * height for name in ('S0', 'K1', 'X0', 'X1', 'T1', 'T2')}
    for dispatch in dispatches:
        op = dispatch['op']
        block = dispatch['model_block']
        start, end = dispatch['rows']
        reads, writes = dispatch['reads'], dispatch['writes']
        inputs = []
        if op == 'conv_1':
            output = 'stem'
        else:
            previous = 'stem' if block == 1 else f'block{block - 1}'
            if op == 'c1_relu':
                inputs = [(reads[0], previous, 1)]
                output = f'c1_{block}'
            elif op == 'c2_relu':
                inputs = [('T1', f'c1_{block}', 1)]
                output = f'c2_{block}'
            else:
                inputs = [('T2', f'c2_{block}', 1), (reads[1], previous, 0)]
                output = f'block{block}'
                if op == 'c3_gate_cat':
                    inputs += [('S0', 'stem', 0), ('K1', 'block1', 0), ('T1', f'c1_{block}', 0)]
                    output = 'cat'

        reads_by_row = []
        for allocation, tensor, halo in inputs:
            lo, hi = max(0, start - halo), min(height, end + halo)
            require(all(value == tensor for value in arena[allocation][lo:hi]),
                    f'Tampon {allocation} relu trop tôt ou réécrit : {tensor} [{lo},{hi})')
            reads_by_row.append({'allocation': allocation, 'tensor': tensor, 'rows': [lo, hi]})
        allocation, = writes
        arena[allocation][start:end] = [output] * (end - start)
        dispatch['reads_by_row'] = reads_by_row
        dispatch['produces'] = {'allocation': allocation, 'tensor': output, 'rows': [start, end]}
    require(all(row == 'cat' for row in arena['S0']), 'Sortie du corps SPAN incomplète')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    parser.add_argument('capture_receipt', type=Path)
    parser.add_argument('source', type=Path, help='span_native16.cu du candidat exact')
    parser.add_argument('model_inventory', type=Path, help='Inventaire ONNX SPAN avec poids authentifiés')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    capture_receipt = json.loads(args.capture_receipt.read_text())
    payload = args.trace.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    require(digest == capture_receipt['trace_sha256'], 'Trace différente')
    span_ids = {row['id'] for row in capture_receipt['rows'] if 'SpanFp8Engine::body(' in row['caller']}
    traces = {trace['id']: trace for trace in map(json.loads, payload.splitlines())}
    expected = recipe()
    require(span_ids, 'Aucune capture du corps SPAN')
    mappings = {graph: validate(expected, traces[graph]) for graph in sorted(span_ids)}
    inventory = args.model_inventory.read_bytes()
    model, = (model for model in json.loads(inventory)['models'].values()
              if Path(model['file']).name == '2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx')
    operands, tail = model_operands(model)
    for dispatch in expected:
        dispatch['onnx_operands'] = operands[dispatch['op'], dispatch['model_block']]
    verify_row_lifetimes(expected)
    result = {'scope': 'Corps SPAN natif, C64 vertical, tranches de 128 lignes, 8 blocs. Queue hors capture.',
              'trace_sha256': digest, 'source_sha256': hashlib.sha256(args.source.read_bytes()).hexdigest(),
              'model_sha256': model['sha256'], 'model_inventory_sha256': hashlib.sha256(inventory).hexdigest(),
              'shape_hwc': [HEIGHT, WIDTH, CHANNELS], 'mappings': mappings, 'lifetimes_verified_by_row': True,
              'dispatches': expected,
              'tail_outside_capture': tail}
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    print(f'{len(expected)} dispatchs vérifiés dans {len(mappings)} captures SPAN')


if __name__ == '__main__':
    main()
