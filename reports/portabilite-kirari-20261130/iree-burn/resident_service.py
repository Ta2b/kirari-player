"""Courtes mesures descriptives IREE/Burn, mêmes fixtures FP16 et données résidentes."""

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile

import numpy as np

from graphs import HERE, sha
from prepare_burn import IDS
from qualify_cpu import measure
from qualify_vulkan import gpu_locks, reference

sys.path.insert(0, str(HERE.parent))
from fixture_oracle import authenticate, payload

ARTIFACTS = HERE / 'artifacts'
GPU = 'NVIDIA GeForce RTX 4070 Ti'
UUID = '734b8f77-0247-bd1e-82eb-5a94bb031e31'
PCI = '0000:01:00.0'


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def previous(backend, case):
    if backend == 'burn':
        name = f'burn-vulkan-{case}-quality.json'
    elif case == 'rife':
        name = 'rife-vulkan-ada-quality-retry.json'
    else:
        name = f'{case}-vulkan-ada-no-mma-quality.json'
    path = ARTIFACTS / name
    d = json.loads(path.read_text())
    require(d['case'] == IDS[case] and d['difference']['type'] == 'float16', 'référence fonctionnelle différente')
    return path, d


def iree_command(case, out):
    path, prior = previous('iree', case)
    d = prior['difference']
    cmd = [sys.executable, '-B', str(HERE / 'qualify_vulkan.py'), '--execute-vulkan', '--case', case, '--target', 'ada',
           '--variant', 'standard' if case == 'rife' else 'no-mma-target', '--device', 'vulkan://' + UUID,
           '--expect-device-name', GPU, '--iterations', '10', '--warmup', '3', '--report', str(out)]
    for name, key in [('max-abs', 'max_abs'), ('p99-abs', 'p99_abs'), ('rms', 'rms')]:
        cmd += ['--' + name, str(d[key])]
    return {'previous': str(path), 'previous_sha256': sha(path), 'command': cmd,
            'gate_scope': 'métriques du même binaire/modèle IREE déjà observées, pas un seuil produit commun'}


def gpu_summary():
    return subprocess.check_output(['nvidia-smi', '--query-gpu=name,utilization.gpu,utilization.decoder,'
                                    'utilization.encoder,temperature.gpu,clocks.sm', '--format=csv,noheader'],
                                   text=True, timeout=5).strip()


def burn(args):
    prior_path, prior = previous('burn', args.case)
    require(args.binary and args.binary.is_file(), 'binaire de service Burn requis')
    generated = ARTIFACTS / 'burn-generated'
    required = {f'{graph}.{ext}' for graph in IDS for ext in ('rs', 'bpk')}
    found = set()
    for line in (generated / 'SHA256SUMS').read_text().splitlines():
        digest, name = line.split(None, 1)
        if name in required:
            require(name not in found and sha(generated / name) == digest, 'code/poids générés modifiés')
            found.add(name)
    require(found == required, 'inventaire code/poids générés incomplet')
    case = next(c for c in json.loads((HERE.parent / 'fixtures.json').read_text())['cases'] if c['id'] == IDS[args.case])
    model, name = authenticate(case)
    values = payload(case)
    expected, input_sha = reference(case, model, name, values)
    require(prior['input_sha256'] == input_sha and prior['model_sha256'] == case['sha256'], 'référence modèle/entrée différente')
    require(shutil.disk_usage('/dev/shm').free >= 1024**3, 'scratch RAM insuffisant')
    result = {'backend': 'burn-vulkan-dev-host', 'case': case['id'], 'model_sha256': case['sha256'], 'input_sha256': input_sha,
              'binary_sha256': sha(args.binary), 'previous_sha256': sha(prior_path), 'status': 'pending',
              'scope': 'forward + device.sync host service, weights/input resident, 3 warmups/10 samples, no transfers timed; diagnostic only'}
    try:
        with tempfile.TemporaryDirectory(dir='/dev/shm', prefix='kirari-burn-service-') as folder, gpu_locks():
            work = Path(folder)
            for directory in ('cache', 'config', 'data', 'tmp'):
                (work / directory).mkdir()
            env = {**os.environ, 'RUST_LOG': 'warn', 'RAYON_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1',
                   'XDG_CACHE_HOME': str(work / 'cache'), 'XDG_CONFIG_HOME': str(work / 'config'),
                   'XDG_DATA_HOME': str(work / 'data'), 'TMPDIR': str(work / 'tmp'),
                   'BURN_CACHE_DIR': str(work / 'cache/burn'), 'CUBECL_ENVIRONMENT_RECORDS': 'off'}
            source, qualified, final = (work / name for name in ('input.f16', 'qualified.f16', 'final.f16'))
            values.tofile(source)
            command = [str(args.binary.resolve()), args.case, str(source), str(qualified), '-', '0',
                       '--execute-vulkan', '0', GPU, PCI]
            result['gpu_before'] = gpu_summary()
            q = subprocess.run(command, env=env, cwd=work, capture_output=True, text=True, timeout=90)
            result['quality_log'] = q.stdout + q.stderr
            require(q.returncode == 0, 'Burn qualification initiale refusée')
            actual = np.fromfile(qualified, dtype='<f2').reshape(expected.shape)
            metrics = measure(actual, expected)
            result['difference'] = metrics
            limits = {key: prior['difference'][key] for key in ('max_abs', 'p99_abs', 'rms')}
            result['same_variant_limits'] = limits
            require(all(metrics[key] <= value for key, value in limits.items()), 'sortie différente, métrique dégradée ; aucun chrono')
            del actual
            command[3:6] = [str(final), str(qualified), '10']
            run = subprocess.run(command, env=env, cwd=work, capture_output=True, text=True, timeout=90)
            result['service_log'] = run.stdout + run.stderr
            require(run.returncode == 0 and sha(qualified) == sha(final), 'Burn service ou parité après série refusé')
            rows = [line.split(',') for line in run.stdout.splitlines() if line.startswith('service_us,')]
            require(len(rows) == 10 and all(row[1] == str(i) for i, row in enumerate(rows)), 'série incomplète')
            samples = [float(row[2]) for row in rows]
            require(all(math.isfinite(x) and x > 0 for x in samples), 'chrono invalide')
            result.update(series_us=samples, service_us={'median': statistics.median(samples),
                          'p95': float(np.percentile(samples, 95)), 'p99': float(np.percentile(samples, 99))},
                          output_sha256=sha(final), gpu_after=gpu_summary(), status='diagnostic-executed')
    except Exception as e:
        result.update(status='diagnostic-failed', error=f'{type(e).__name__}: {e}')
        raise
    finally:
        args.out.write_text(json.dumps(result, indent=2) + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case', choices=IDS, required=True)
    p.add_argument('--backend', choices=['iree', 'burn'], required=True)
    p.add_argument('--binary', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--local-authorized', action='store_true')
    args = p.parse_args()
    args.out = args.out.resolve()
    require(args.out.parent == ARTIFACTS and not args.out.exists() and 'service' in args.out.name, 'reçu neuf requis')
    if args.backend == 'iree':
        plan = iree_command(args.case, args.out)
        if args.local_authorized:
            subprocess.run(plan['command'], check=True, timeout=180)
        else:
            print(json.dumps(plan, indent=2))
    elif args.local_authorized:
        burn(args)
    else:
        path, d = previous('burn', args.case)
        print(json.dumps({'previous': str(path), 'previous_sha256': sha(path), 'scope': 'no GPU',
                          'limits_from_same_variant': {k: d['difference'][k] for k in ('max_abs', 'p99_abs', 'rms')}}, indent=2))


if __name__ == '__main__':
    main()
