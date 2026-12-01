#!/usr/bin/env python3
"""Inventorie les chaînes capturées et identifie leurs appelants dans le binaire exact."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def sha(content):
    return hashlib.sha256(content).hexdigest()


def describe(graph, caller):
    nodes = graph['nodes']
    assert [node['id'] for node in nodes] == list(range(len(nodes)))
    incoming, next_node = set(), {}
    for parent, child, edge_type, from_port, to_port in graph['edges']:
        assert 0 <= parent < len(nodes) and 0 <= child < len(nodes)
        assert parent not in next_node and child not in incoming
        assert edge_type == from_port == to_port == 0
        incoming.add(child)
        next_node[parent] = child
    roots = set(range(len(nodes))) - incoming
    assert len(roots) == 1
    order = []
    current = roots.pop()
    while current is not None:
        assert current not in order, 'Cycle dans la capture'
        order.append(current)
        current = next_node.get(current)
    assert len(order) == len(nodes)
    names = [nodes[i].get('symbol') for i in order]
    sequence = [{key: nodes[i].get(key) for key in ('type', 'symbol', 'launch')} for i in order]
    return {'id': graph['id'], 'caller': caller, 'nodes': len(nodes), 'edges': len(next_node),
            'linear': True, 'known_symbols': sum(bool(symbol) for symbol in names),
            'unique_symbols': len({symbol for symbol in names if symbol}),
            'recovered_by_driver': sum(bool(node.get('symbol')) and node.get('driver_query_attempted', False)
                                       for node in nodes),
            'node_sequence_sha256': sha(json.dumps(sequence, sort_keys=True).encode()),
            'topological_order': order}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    module = args.folder / 'kirari_backend_tensorrt.so'
    link = json.loads((args.folder / 'link.json').read_text())
    assert sha(module.read_bytes()) == link['instrumented_sha256']
    trace = (args.folder / 'captures.ndjson').read_bytes()
    rows = []
    for graph in map(json.loads, trace.splitlines()):
        address = hex(graph['caller_offset'] - 1)
        caller = subprocess.check_output(['addr2line', '-fC', '-e', str(module), address], text=True).splitlines()[0]
        rows.append(describe(graph, caller))
    assert rows and len({row['id'] for row in rows}) == len(rows)
    result = {'trace_sha256': sha(trace), 'module_sha256': link['instrumented_sha256'],
              'scope': 'Topologie des captures CUDA effectives, sans données ni paramètres de pointeur.',
              'rows': rows}
    (args.folder / 'receipt.json').write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    print(f'{len(rows)} captures, {sum(row["known_symbols"] for row in rows)}/{sum(row["nodes"] for row in rows)} symboles')


if __name__ == '__main__':
    main()
