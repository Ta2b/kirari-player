"""One cold TensorRT FP32-flow probe. The default only checks inputs on CPU."""

import argparse
import math
import re
import resource
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

import mixed_flow as flow
import probe as p


MODEL = flow.OUT / 'gmflow.xy-f32.onnx'
OUT = p.HERE / 'mixed-flow-trt-v1'
CAP = 250 * 1024**2
FILE_CAP = 96 * 1024**2
CASES = ('mire-translation', 'mire-occlusion', 'real-ab', 'real-bc')
MAX_MASK_FLIPS = 17  # Seuil historique de 45 dB pour chaque plan binaire de 552 960 pixels.


def inspector(document):
    expected = p.m3.contract(p.load(p.HIST / 'layers.json'))
    for role in flow.FLOWS:
        expected[role]['dtype'] = 'Float'
    actual = {}
    for tensor in document['I/O Tensors']:
        role = tensor['Name']
        p.check(role in expected and role not in actual, 'binding ' + role)
        profile, = tensor['ProfileInfo']
        p.check(tensor['Location'] == 'Device' and tensor['IsShapeInferenceIO'] is False and
                re.search(r'\bkLINEAR\b', profile['Format']), 'profil linéaire ' + role)
        actual[role] = dict(mode=tensor['IOMode'], shape=tensor['Dimensions'],
                            dtype=tensor['DataType'], format='kLINEAR')
        if role == 'frames':
            p.check(all(tuple(profile[key]) == p.m3.SHAPE for key in ('MinShape', 'OptShape', 'MaxShape')),
                    'entrée fixe')
    p.check(actual == expected, 'types/formes Inspector')
    layers = document['Layers']
    p.check(layers and not any('tf32' in (layer.get('TacticName') or '').lower() for layer in layers),
            'tactique TF32 explicite')
    return {'bindings': actual, 'engine': p.m3.inspection(document)}


def build_command(out):
    overrides = {'--onnx': MODEL, '--saveEngine': out / 'model.plan',
                 '--exportLayerInfo': out / 'build.layers.json', '--timingCacheFile': out / 'timing.cache'}
    command = p.load(p.HIST / 'build.command.json')
    p.check(command[0] == str(p.TRTEXEC) and '--noTF32' in command and '--skipInference' in command,
            'recette historique full-control')
    effective = []
    for arg in command:
        key = arg.split('=', 1)[0]
        effective.append(f'{key}={overrides[key]}' if key in overrides else arg)
    return effective


def preflight():
    manifest, _ = p.preflight()
    receipt = p.load(flow.OUT / 'receipt.json')
    p.check(p.sha(MODEL) == receipt['model_sha'] and set(receipt['boundaries']) == flow.FLOWS,
            'candidat CPU attesté')
    stock = {}
    for case in CASES:
        source = p.CPU / case / 'input.f16'
        entry = manifest['cases'][case]
        p.check(p.sha(source) == entry['input_sha256'], case)
        stock[case] = p.load(p.mask.BASE / case / 'metrics.json')
        p.check(set(stock[case]) == set(p.m3.OUTPUTS), 'témoin M3 ' + case)
        for role, expected in entry['outputs'].items():
            oracle = source.parent / expected['file']
            p.check(p.sha(oracle) == expected['sha256'], case + '/' + role)
    return manifest, stock


def run(command, path, log, timeout, *, file_cap=FILE_CAP):
    def limits():
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        resource.setrlimit(resource.RLIMIT_FSIZE, (file_cap, file_cap))

    p.dump(path / f'{log}.argv.json', command)
    with (path / f'{log}.log').open('x') as output:
        subprocess.run(command, cwd=path, env=p.env(path), stdout=output, stderr=subprocess.STDOUT,
                       check=True, timeout=timeout, preexec_fn=limits)
    loaded = [line.split('calling init:', 1)[1].strip()
              for file in path.glob('loader.*') for line in file.read_text(errors='replace').splitlines()
              if 'calling init:' in line and line.strip().endswith('/libnvinfer.so.11')]
    p.check(loaded == [str(p.RUNTIME / 'libnvinfer.so.11')], 'runtime réellement chargé')


def size_guard():
    p.check(sum(q.stat().st_size for q in OUT.rglob('*') if q.is_file()) < CAP, 'budget disque du banc')


def raw_output_name(role, shape):
    filename = p.m3.raw_filename(role, 'output', shape)
    if role in flow.FLOWS:
        return filename.removesuffix('.fp16.raw') + '.fp32.raw'
    return filename


def capture(case, manifest, stock, expected_inspector):
    source = p.CPU / case / 'input.f16'
    layers = OUT / f'{case}.layers.json'
    command = [str(p.TRTEXEC), f'--loadEngine={OUT / "model.plan"}', f'--loadInputs=frames:{source}',
               '--warmUp=0', '--duration=0', '--iterations=1', '--dumpRawBindingsToFile',
               f'--exportLayerInfo={layers}']
    with tempfile.TemporaryDirectory(prefix=case + '-', dir=OUT) as directory:
        folder = Path(directory)
        run(command, folder, 'infer', 120)
        actual_inspector = inspector(p.load(layers))
        p.check(actual_inspector == expected_inspector, 'Inspector après désérialisation ' + case)
        size_guard()
        dumped_frames = folder / p.m3.raw_filename('frames', 'input', p.m3.SHAPE)
        p.check(p.sha(dumped_frames) == manifest['input_sha256'], 'entrée effective ' + case)
        rows = {}
        for role, shape in p.m3.OUTPUTS.items():
            raw = folder / raw_output_name(role, shape)
            dtype = '<f4' if role in flow.FLOWS else '<f2'
            p.check(raw.stat().st_size == math.prod(shape) * np.dtype(dtype).itemsize, role)
            actual = np.fromfile(raw, dtype).reshape(shape)
            oracle = np.fromfile(source.parent / manifest['outputs'][role]['file'], '<f4').reshape(shape)
            row = p.m3.metrics(actual, oracle, role)
            row.update(eligible=p.m3.eligible(row, stock[role], role), sha256=p.sha(raw))
            if role == p.mask.METRIC:
                row['mask_flips'] = [int(np.count_nonzero(actual[:, i] != oracle[:, i])) for i in (12, 13)]
                row['masks_binary'] = bool(np.isin(actual[:, 12:14], (0, 1)).all())
                row['eligible'] = bool(row['eligible'] and row['masks_binary'] and
                                       max(row['mask_flips']) <= MAX_MASK_FLIPS)
            rows[role] = row
            if case == CASES[0]:
                raw.rename(OUT / raw.name)
        for file in folder.glob('infer.*'):
            file.rename(OUT / f'{case}.{file.name}')
        for file in folder.glob('loader.*'):
            file.rename(OUT / f'{case}.{file.name}')
    p.dump(OUT / f'{case}.metrics.json', rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local-authorized', action='store_true')
    args = parser.parse_args()
    manifest, stock = preflight()
    if not args.local_authorized:
        print('Prévol CPU OK, quatre paires, six bindings FP32, RTX non utilisée.')
        return
    p.check(not OUT.exists() and shutil.disk_usage(OUT.parent).free > p.m3.MIN_FREE + CAP,
            'sortie neuve et réserve disque')
    with p.split.gpu_lock(quiet=False):
        OUT.mkdir()
        p.graphics_preflight(OUT)
        run(build_command(OUT), OUT, 'build', 1200)
        inspection = inspector(p.load(OUT / 'build.layers.json'))
        p.dump(OUT / 'inspection.json', inspection)
        size_guard()
        cases = {case: capture(case, manifest['cases'][case], stock[case], inspection) for case in CASES}
    failures = [[case, role] for case, rows in cases.items() for role, row in rows.items() if not row['eligible']]
    p.dump(OUT / 'decision.json', {'model_sha': p.sha(MODEL), 'plan_sha': p.sha(OUT / 'model.plan'),
                                  'failures_m3': failures, 'passes_m3': 36 - len(failures),
                                  'scope': 'Candidate privé, une construction, aucun chrono ni promotion.'})
    size_guard()
    raise SystemExit(bool(failures))


if __name__ == '__main__':
    main()
