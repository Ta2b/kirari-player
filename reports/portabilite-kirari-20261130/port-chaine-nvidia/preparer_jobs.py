"""Materialize the profiled convolution fixtures consumed by graph conversion tools."""

import argparse
import hashlib
import json
from pathlib import Path

import onnx

from extrait_convolutions import INVENTORY, extract
from inventaire_convolutions import HERE, ROOT, sha


DEFAULT_OUT = ROOT / 'build/chantier-nvidia/port-convolutions-fixed-v1'


def pin(port, shape):
    dims = port.type.tensor_type.shape.dim
    if len(dims) != len(shape):
        raise ValueError(f'Rang de tenseur incohérent : {port.name}')
    for dim, value in zip(dims, shape, strict=True):
        if dim.HasField('dim_value') and dim.dim_value > 0 and dim.dim_value != value:
            raise ValueError(f'Dimension du tenseur incohérente : {port.name}')
        dim.dim_value = value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shapes', type=Path, default=HERE / 'formes-lecture-v2.json')
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    inv = json.loads(INVENTORY.read_text())
    profiles = json.loads(args.shapes.read_text())
    if profiles['inventory_sha256'] != sha(INVENTORY):
        raise ValueError('Inventaire des formes différent')
    out = args.out.resolve()
    out.mkdir()
    jobs = {}
    unknown = []
    for model in inv['graphs']:
        mid = model['id']
        path = Path(model['path'])
        if sha(path) != model['sha256']:
            raise ValueError(f'Poids modifiés : {mid}')
        original = onnx.load(path)
        shapes = profiles['models'][mid]['fixed']
        for row in (r for r in inv['convolutions'] if r['model'] == mid):
            profile = shapes.get(row['id'])
            if profile is None:
                unknown.append(row['id'])
                continue
            isolated = extract(original, row)
            activation, = isolated.graph.input
            result, = isolated.graph.output
            pin(activation, profile['input'])
            pin(result, profile['output'])
            onnx.checker.check_model(isolated, full_check=True)
            payload = isolated.SerializeToString(deterministic=True)
            job = out / f'conv-{len(jobs):04d}.onnx'
            job.write_bytes(payload)
            jobs[row['id']] = {'path': str(job), 'sha256': hashlib.sha256(payload).hexdigest(),
                               'source': mid, 'node': row['name'], 'original_index': row['location'],
                               'profile': profile}
    receipt = {'inventory_sha256': sha(INVENTORY), 'shapes_sha256': sha(args.shapes), 'pieces': jobs,
               'unresolved': unknown, 'scope': 'Convolutions d’origine, formes vidéo et tenseurs de paramètres attestés.'}
    (out / 'jobs.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n')
    print(f'{len(jobs)} modèles ONNX à formes fixes, {len(unknown)} formes encore à résoudre.')
    return int(bool(unknown))


if __name__ == '__main__':
    raise SystemExit(main())
