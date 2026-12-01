#!/usr/bin/env python3
"""Vérifie le vrai raccord CMake du candidat GMFSS revu, dans un arbre RAM neuf."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[2]
UP = ROOT / 'build/chantier-nvidia/upgrade-11.5-20261130'
SOURCE = UP / 'rc115-stack-only-candidate'
PATCH = Path(__file__).parent / 'gmfss-split-product/candidate-fullf32-115-reviewed-v2.patch'
ORACLE = Path(__file__).parent / 'gmfss-split-product/oracle-sparse-v1/oracle.deflate'
BASE = 'fb6b1b58d4d3054904bbaff3ec60e23b322b2168'
PATCH_SHA = '375bf58e50ab04982112a5e2b9256713c013187a92e0abfd43d84a21f07fe13e'
ORACLE_SHA = '39f24411e28d4423d0d651f8ba25fba28a729b406893749a1f3009910992c135'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def run(argv, log, cwd=None, timeout=120):
    with log.open('x') as f:
        result = subprocess.run(argv, cwd=cwd, stdout=f, stderr=subprocess.STDOUT, timeout=timeout)
    require(result.returncode == 0, f'{log.name} exit {result.returncode}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scratch', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    scratch, out = a.scratch.resolve(), a.out.resolve()
    require(scratch.parent == Path('/dev/shm') and scratch.name.startswith('kirari-gmfss-cmake-') and
            out.parent == Path(__file__).resolve().parent and sha(PATCH) == PATCH_SHA, 'identité inattendue')
    require(subprocess.check_output(['git', '-C', str(SOURCE), 'rev-parse', 'HEAD'], text=True).strip() == BASE,
            'base RC11 différente')
    require(ORACLE.stat().st_size == 5824371 and sha(ORACLE) == ORACLE_SHA, 'oracle différent')
    scratch.mkdir()
    out.mkdir()
    source = scratch / 'src'
    source.mkdir()
    with subprocess.Popen(['git', '-C', str(SOURCE), 'archive', BASE], stdout=subprocess.PIPE) as archive:
        unpack = subprocess.run(['tar', '-x', '-C', str(source)], stdin=archive.stdout, timeout=60)
        archive.stdout.close()
        require(unpack.returncode == 0 and archive.wait() == 0, 'archive RC11 invalide')
    run(['git', 'apply', '--check', str(PATCH)], out / 'apply-check.log', source)
    run(['git', 'apply', str(PATCH)], out / 'apply.log', source)
    # Préserver les options réellement utilisées du build Release de référence, pas les chemins de sortie.
    fields = {'CMAKE_PREFIX_PATH', 'CMAKE_CUDA_COMPILER', 'CMAKE_CUDA_ARCHITECTURES',
              'KIRARI_CUDA_ARCHITECTURES', 'KIRARI_ANIMEJANAI_ONNX_DIR', 'KIRARI_MODELS_DIR',
              'KIRARI_IMGUI_DIR', 'KIRARI_GLSLC', 'KIRARI_SPIRV_VAL', 'KIRARI_PATCHELF',
              'KIRARI_TENSORRT_INCLUDE_DIR', 'KIRARI_TENSORRT_ROOT', 'KIRARI_NVINFER_LIBRARY',
              'KIRARI_NVONNXPARSER_LIBRARY', 'KIRARI_TRTEXEC', 'KIRARI_TRTEXEC_RAW_VENDOR',
              'KIRARI_WITH_CUDA', 'KIRARI_WITH_SPAN_FP16', 'KIRARI_WITH_SPAN_FP8', 'KIRARI_TRANSITIVE_RPATH',
              'KIRARI_DEV_BACKEND_PATHS', 'KIRARI_PCH', 'KIRARI_RELEASE_REPO'}
    opts = {}
    for line in (UP / 'build/CMakeCache.txt').read_text().splitlines():
        if ':' not in line or '=' not in line or line.startswith(('#', '//')):
            continue
        name, rest = line.split(':', 1)
        if name in fields:
            opts[name] = rest.split('=', 1)[1]
    require(set(opts) == fields and opts['KIRARI_TRTEXEC_RAW_VENDOR'] == 'ON' and opts['KIRARI_WITH_CUDA'] == 'ON',
            'profil CUDA exact incomplet')
    cells = []
    for enabled in (False, True):
        tag = 'on' if enabled else 'off'
        build = scratch / ('build-' + tag)
        argv = ['cmake', '-S', str(source), '-B', str(build), '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release',
                '-DKIRARI_BUILD_TESTS=ON', '-DKIRARI_BUILD_PLAYER=ON', '-DKIRARI_HARDWARE_TESTS=OFF',
                '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON',
                *[f'-D{k}={v}' for k, v in sorted(opts.items())],
                f'-DKIRARI_EXPERIMENTAL_GMFSS_SPLIT115={tag.upper()}', f'-DKIRARI_GMFSS_SPLIT_ORACLE={ORACLE}']
        run(argv, out / f'configure-{tag}.log', timeout=180)
        entries = json.loads((build / 'compile_commands.json').read_text())
        guards = [entry for entry in entries if Path(entry['file']).name == 'gmfss_split_guard.cpp']
        require(len(guards) == 1 and ('KIRARI_GMFSS_SPLIT_ORACLE_PATH' in guards[0]['command']) == enabled,
                'option/default CMake différente')
        cells.append({'enabled': enabled, 'argv': argv, 'guard_command': guards[0]['command'],
                      'compile_commands_sha256': sha(build / 'compile_commands.json')})
    report = {'base': BASE, 'patch_sha256': sha(PATCH), 'oracle_sha256': sha(ORACLE), 'cells': cells,
              'scratch': str(scratch), 'scope': 'configuration CMake réelle ON/OFF uniquement, aucune compilation GPU'}
    (out / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
    print('CMake ON/OFF PASS', flush=True)


if __name__ == '__main__':
    main()
