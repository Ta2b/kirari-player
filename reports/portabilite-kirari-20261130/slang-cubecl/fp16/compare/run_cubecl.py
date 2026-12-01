"""CubeCL CMMA direct RIFE C16 ; contrôle CPU par défaut, GPU sur réservation explicite."""
import argparse
import fcntl
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
from run_compare import check, dump, job, plan, prepare, root, run, sha, snapshot

binary = Path('/dev/shm/kirari-cubecl.m5uCuD/target/release/cubecl_cmma_rife')
binary_sha = '3d96c728c7bd7ea283ffc74ca0bf5695d97252472114d0248ab3b795b07fc7ae'
mode = 'rife-c16-acc32'


def run_cubecl(spec, folder, out, reps):
    out.mkdir()
    before = snapshot(out/'gpu-before.csv')
    with tempfile.TemporaryDirectory(dir='/dev/shm', prefix='kirari-cmma-run.') as d:
        raw = Path(d)/'out.f16'
        argv = [str(binary), str(folder), str(raw), str(spec['width']), str(spec['height']), str(reps)]
        dump(out/'command.json', argv)
        env = {**os.environ, 'VK_ICD_FILENAMES': '/usr/share/vulkan/icd.d/nvidia_icd.json',
               'VK_DRIVER_FILES': '/usr/share/vulkan/icd.d/nvidia_icd.json', 'CUDA_VISIBLE_DEVICES': '',
               'XDG_CACHE_HOME': str(Path(d)/'xdg-cache'), '__GL_SHADER_DISK_CACHE_PATH': str(Path(d)/'nv-cache')}
        with (out/'run.log').open('w') as f:
            subprocess.run(argv, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=60, check=True)
        check(sha(raw) == sha(folder/'rife.ref.f16'), 'sortie CubeCL hors oracle exact')
        log = (out/'run.log').read_text()
        samples = [float(v) for v in re.findall(r'^gpu_us_[12]\s+([0-9.eE+\-]+)$', log, re.M)]
        check(len(samples) == 2*reps and (not samples or np.isfinite(samples).all() and min(samples) > 0), 'timestamps incomplets/non finis')
        result = {'mode': mode, 'shape': [spec['height'], spec['width'], 16], 'variant': 'cubecl-cmma-halo',
                  'output_sha256': sha(raw), 'fixture_sha256': sha(folder/'manifest.json'),
                  'binary_sha256': binary_sha, 'exact': True, 'gpu_us': samples,
                  'before': before, 'after': snapshot(out/'gpu-after.csv')}
        if samples:
            result.update(p50_us=float(np.quantile(samples, .5)), p95_us=float(np.quantile(samples, .95)))
        dump(out/'result.json', result)
        print(mode, result['variant'], spec['width'], spec['height'], 'exact', result.get('p50_us', 'quality'), flush=True)
        return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--local-authorized', action='store_true')
    p.add_argument('--measure', action='store_true')
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    specs = plan()
    if not a.local_authorized:
        check(not a.measure, 'timing sur créneau seulement')
        print('CPU PASS : contrat RIFE C16, sources et modules GLSL ; aucun GPU')
        raise SystemExit(0)
    check(a.out and not a.out.exists() and a.out.resolve().parent == job, 'sorties neuves du banc')
    check(sha(binary) == binary_sha, 'binaire CubeCL RAM modifié')
    out = a.out.resolve()
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as l1, (root/'build/chantier-nvidia/rtx.lock').open('rb') as l2:
        for lock in (l1, l2):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out.mkdir()
        snapshot(out/'gpu-before.csv')
        quality, timed = [], []
        try:
            with tempfile.TemporaryDirectory(dir='/dev/shm', prefix='kirari-cmma-fixture.') as d:
                for shape in ('tiny', 'real'):
                    folder = Path(d)/shape
                    proof = prepare(folder, 16, shape)
                    dump(out/f'{shape}-fixture.json', proof)
                    spec = specs[f'{mode}-{shape}']
                    quality.append(run_cubecl(spec, folder, out/f'{shape}-cubecl', 0))
                    quality.append(run(spec, 'glsl-halo', folder, out/f'{shape}-glsl', 0))
                # Le moindre échec précédent annule toute mesure. Ordre ABBA préfixé.
                if a.measure:
                    for i, arm in enumerate(('cubecl-cmma-halo', 'glsl-halo', 'glsl-halo', 'cubecl-cmma-halo')):
                        receipt = out/f'{i:02}-{arm}'
                        timed.append(run_cubecl(spec, folder, receipt, 8) if arm.startswith('cubecl') else run(spec, arm, folder, receipt, 8))
            summary = {'quality_runs': quality, 'timed_runs': timed, 'complete': True,
                       'diagnostic_only': True, 'statistics': {}}
            for arm in ('cubecl-cmma-halo', 'glsl-halo'):
                values = [v for r in timed if r['variant'] == arm for v in r['gpu_us']]
                if values:
                    summary['statistics'][arm] = {'n': len(values), 'p50_us': float(np.quantile(values, .5)),
                                                   'p95_us': float(np.quantile(values, .95)),
                                                   'per_run_p50_us': [r['p50_us'] for r in timed if r['variant'] == arm]}
            dump(out/'summary.json', summary)
        finally:
            snapshot(out/'gpu-after.csv')
