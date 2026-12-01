#!/usr/bin/env python3
"""Inventorie le vocabulaire utilisé par les modèles de Kirari et les captures disponibles."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re

import onnx

from kirari_convert import HERE, PRODUCTION, ROOT, load
from span_replay_oracle import digest, require


PORT = HERE.parent / 'port-chaine-nvidia'
RC11 = ROOT / 'build/chantier-nvidia/upgrade-11.5-20261130/src/src/gpu/ir/ops.cpp'


def names_of_ir(path):
    return {'Constant', *re.findall(r'\{OpKind::\w+, "([^"]+)"', path.read_text())}


def graph_nodes(graph):
    for node in graph.node:
        yield (node.domain or 'ai.onnx', node.op_type)
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                yield from graph_nodes(attr.g)
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for child in attr.graphs:
                    yield from graph_nodes(child)


def missing(counts, registry):
    return {f'{domain}:{op}': total for (domain, op), total in sorted(counts.items())
            if domain != 'ai.onnx' or op not in registry}


def inventory():
    rows = load(PORT / 'inventaire-onnx-v1/summary.json')['graphs']
    rc11 = names_of_ir(RC11)
    current = names_of_ir(ROOT / 'src/gpu/ir/ops.cpp')
    all_ops = Counter()
    models = {}
    for row in rows:
        path = Path(row['path'])
        require(digest(path) == row['sha256'], f'Modèle différent : {row["id"]}')
        model = onnx.load(path, load_external_data=False)
        counts = Counter(graph_nodes(model.graph))
        all_ops.update(counts)
        models[row['id']] = {
            'sha256': row['sha256'],
            'nodes': counts.total(),
            'operators': {f'{domain}:{op}': n for (domain, op), n in sorted(counts.items())},
            'not_registered_rc11': missing(counts, rc11),
            'not_registered_worktree': missing(counts, current),
        }
    trace = PRODUCTION / 'captures.ndjson'
    receipt = load(PRODUCTION / 'receipt.json')
    require(digest(trace) == receipt['trace_sha256'], 'Capture CUDA différente')
    captures = {}
    with trace.open() as stream:
        for line in stream:
            graph = json.loads(line)
            node_types = Counter(node['type'] for node in graph['nodes'])
            symbols = Counter(node['symbol'] for node in graph['nodes'] if node.get('symbol'))
            captures[str(graph['id'])] = {'node_types': node_types, 'cuda_symbols': symbols}
    return {'models': models, 'operator_kinds': len(all_ops), 'operator_occurrences': all_ops.total(),
            'not_registered_rc11': missing(all_ops, rc11), 'not_registered_worktree': missing(all_ops, current),
            'trace_sha256': receipt['trace_sha256'], 'captures': captures,
            'scope': 'Opérateurs ONNX et symboles de la capture disponible, hors couverture des shaders et des formes'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    report = inventory()
    with args.out.open('x') as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
        stream.write('\n')
    print(f'{len(report["models"])} modèles, {report["operator_kinds"]} types ONNX, {len(report["captures"])} captures')
