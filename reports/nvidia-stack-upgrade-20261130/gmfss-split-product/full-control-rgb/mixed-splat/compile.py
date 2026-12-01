"""Compile the two original and mixed CUDA consumers without using a GPU."""

import argparse
import hashlib
import json
import os
import shlex
import shutil
import subprocess
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
CAMPAIGN = ROOT / 'build/chantier-nvidia'
UPGRADE = CAMPAIGN / 'upgrade-11.5-20261130'
BASE = UPGRADE / 'rc115-stack-only-candidate'
BUILD = UPGRADE / 'build'
DIR = Path('gpu/cuda/backend')
FILES = ('gmfss_kernels.cu', 'gmfss_splat_indexed.cu')
HEADER = 'gmfss_kernels.h'
CUDA = Path('/opt/cuda/targets/x86_64-linux')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def run(command, cwd, prefix):
    prefix.with_suffix('.argv.json').write_text(json.dumps(list(map(str, command)), indent=2) + '\n')
    with prefix.with_suffix('.log').open('x') as log:
        subprocess.run(command, cwd=cwd, env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''},
                       stdout=log, stderr=subprocess.STDOUT, check=True, timeout=180)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    if out.parent != CAMPAIGN or not out.name.startswith('gmfss-mixed-splat-') or out.exists():
        parser.error('répertoire neuf gmfss-mixed-splat-* dans le chantier NVIDIA')
    if shutil.disk_usage(out.parent).free < 2 * 1024**3:
        parser.error('espace disque insuffisant')
    db = json.loads((BUILD / 'compile_commands.json').read_text())
    commands = {Path(c['file']).name: c for c in db if Path(c['file']).name in FILES}
    assert set(commands) == set(FILES)
    out.mkdir()
    source = out / 'candidate/src'
    (source / DIR).mkdir(parents=True)
    for name in (*FILES, HEADER):
        src = BASE / 'src' / DIR / name
        assert sha(src) == sha(UPGRADE / 'src/src' / DIR / name), name
        shutil.copyfile(src, source / DIR / name)
    run(['patch', '--batch', '--forward', '-p1', '-i', HERE / 'consumer.patch'], source.parent, out / 'patch')
    receipt = {'compiled_for': 'sm_89', 'patch_sha': sha(HERE / 'consumer.patch'), 'sources': {}}
    for name in (*FILES, HEADER):
        receipt['sources'][name] = {'stock': sha(BASE / 'src' / DIR / name), 'mixed': sha(source / DIR / name)}
    objects = []
    for arm, tree in (('stock', BASE / 'src'), ('mixed', source)):
        folder = out / arm
        folder.mkdir()
        for name in FILES:
            flags = shlex.split(commands[name]['command'])
            assert '-O3' in flags and '-DNDEBUG' in flags and any('sm_89' in flag for flag in flags)
            assert any('ptxas-options=--verbose' in flag for flag in flags)
            obj = folder / (name + '.o')
            flags[flags.index('-c') + 1] = str(tree / DIR / name)
            flags[flags.index('-o') + 1] = str(obj)
            flags[1:1] = [f'-I{tree}', f"-I{BASE / 'src'}"]
            prefix = folder / Path(name).stem
            run(flags, folder, prefix)
            assert 'ptxas info' in prefix.with_suffix('.log').read_text() and obj.is_file()
            if arm == 'mixed':
                objects.append(obj)
    lib = BUILD / 'src/kernels/libkirari_kernels.a'
    executable = out / 'probe'
    run(['g++', '-std=c++23', '-O3', '-DNDEBUG', '-Wall', '-Wextra', '-Werror', '-I', source,
         '-I', BASE / 'src', '-isystem', CUDA / 'include', HERE / 'probe.cpp', *objects, lib,
         '-L', CUDA / 'lib', f"-Wl,-rpath,{CUDA / 'lib'}", '-lcudart', '-o', executable], out, out / 'link')
    run([executable], out, out / 'cpu-oracle')
    receipt.update(probe_sha=sha(executable), cpu_reference_archive_sha=sha(lib), gpu_executed=False)
    (out / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print((out / 'cpu-oracle.log').read_text().strip())


if __name__ == '__main__':
    main()
