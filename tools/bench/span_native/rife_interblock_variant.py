"""Derive a reduced-lattice inter-block variant from an existing manifest without duplicating inputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import helper as h, TensorProto as T

from compare_rife_interblock import read
from rife_interblock import fusion, metrics, session, sha, shape


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--mode', default='direct', choices=['direct', 'grid'])
    p.add_argument('--pool', default='slices', choices=['avg', 'slices'])
    p.add_argument('--out', type=Path, required=True, help='candidate ONNX; small adjacent JSON holds proof')
    p.add_argument('--threads', type=int, default=2)
    args = p.parse_args()
    source = json.loads(args.manifest.read_text())
    height, width = source['padded_size']
    k = source['first']
    pieces = [None] * (k + 2)
    for name, digest in source['piece_sha'].items():
        path = Path(name)
        if not path.name.endswith((f'-bloc{k}.onnx', f'-bloc{k+1}.onnx')):
            continue
        if sha(path) != digest:
            raise ValueError(f'piece changed: {path}')
        pieces[k if path.name.endswith(f'-bloc{k}.onnx') else k + 1] = onnx.load(path)
    prod, boundary, _ = fusion(pieces, k, height, width, args.mode, pool=args.pool)
    if args.out.exists():
        raise FileExistsError(args.out)
    onnx.save(prod, args.out)
    cpu, _, _ = fusion(pieces, k, height, width, args.mode, cpu_explicit=True, pool=args.pool)
    cpu.graph.output.append(h.make_tensor_value_info(boundary, T.FLOAT16, shape(k + 1, height, width)))
    s = session(cpu, args.threads)
    evidence = {'source_manifest': str(args.manifest.resolve()), 'source_manifest_sha': sha(args.manifest),
                'mode': args.mode, 'pool': args.pool, 'candidate': str(args.out.resolve()), 'candidate_sha': sha(args.out),
                'times': {}}
    for time, current in source['times'].items():
        def value(spec):
            path = Path(spec['path'])
            if sha(path) != spec['sha256']:
                raise ValueError(f'input or oracle changed: {path}')
            return read(path, spec['shape'])
        first, last, x = s.run(None, {name: value(spec) for name, spec in current['inputs'].items()})
        evidence['times'][time] = {name: metrics(value(current['oracle'][name]), arr)
                                   for name, arr in [('y_first', first), ('x_next', x), ('y_next', last)]}
        print(time, {name: (m['bit_equal_fraction'], m['max_abs']) for name, m in evidence['times'][time].items()},
              flush=True)
    args.out.with_suffix('.cpu.json').write_text(json.dumps(evidence, indent=2))
    return 0 if all(m['bit_equal_fraction'] == 1 and m['nonfinite'] == 0
                    for row in evidence['times'].values() for m in row.values()) else 1


if __name__ == '__main__':
    raise SystemExit(main())
