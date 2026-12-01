"""Mesure les événements SYCL sur la même activation et vérifie l'oracle CUDA séparément aux bords."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qualifier import differences, digest, essai_exclusif


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('build', 'fixture', 'oracles'):
        p.add_argument('--' + arg, type=Path, required=True)
    p.add_argument('--gpu', required=True)
    p.add_argument('--acpp-prefix', type=Path)
    a = p.parse_args()
    root = a.build.resolve()
    binary = root / 'c64-sycl'
    image, weights = a.fixture / 'activations.f16', a.fixture / 'poids.bin'
    environment = dict(os.environ, XDG_DATA_HOME=str(root / 'data'), XDG_CACHE_HOME=str(root / 'cache'))
    if a.acpp_prefix:
        env_lib = str(a.acpp_prefix.resolve() / 'lib')
        environment['LD_LIBRARY_PATH'] = os.pathsep.join(filter(None, (env_lib, environment.get('LD_LIBRARY_PATH'))))
    report = {'sources': {str(p.name): digest(p) for p in (binary, image, weights)}, 'passages': []}
    for w, h, count in [(31, 17, 4), (960, 540, 16)]:
        oracle = a.oracles / f'cuda-direct-{w}x{h}.f16'
        ref = digest(oracle)
        manifest = (a.oracles / 'SHA256SUMS').read_text().split()
        if ref not in manifest or oracle.stat().st_size != w * h * 128:
            raise ValueError(f'Oracle CUDA invalide : {oracle}')
        with essai_exclusif(), tempfile.TemporaryDirectory(dir=root) as temp:
            output = Path(temp) / 'sortie.f16'
            log = root / f'{w}x{h}.log'
            with log.open('w') as stream:
                subprocess.run([binary, image, weights, output, str(w), str(h), str(count)], env=environment,
                               stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=160)
            rows = [line.split('\t', 1) for line in log.read_text().splitlines() if '\t' in line]
            times = [float(t) for tag, t in rows if tag == 'gpu_us']
            device = dict(rows)['device']
            if a.gpu not in device or len(times) != count or min(times) <= 0:
                raise ValueError('Appareil SYCL ou profil incompatible')
            quality = differences(output, oracle, w, h)
            if any(region['non_finis'] for region in quality.values()):
                raise ValueError('Résultat non fini')
            entry = {'width': w, 'height': h, 'gpu': device, 'gpu_us': times,
                     'mediane_us': float(np.median(times)), 'p95_us': float(np.percentile(times, 95)),
                     'sha256_oracle': ref, 'sha256_resultat': digest(output), 'qualite': quality}
            report['passages'].append(entry)
            (root / 'rapport.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
            print(w, h, entry['mediane_us'], entry['p95_us'], quality, flush=True)


if __name__ == '__main__':
    main()
