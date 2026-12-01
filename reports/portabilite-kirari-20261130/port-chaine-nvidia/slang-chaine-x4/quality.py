#!/usr/bin/env python3
"""Rejoue la capture RIFE B2 1920×1088 déjà qualifiée, avec les shaders Slang."""

import argparse
import fcntl
import json
import os
import re
import struct
import subprocess
from pathlib import Path

import numpy as np

import prepare as prep

HERE = Path(__file__).resolve().parent
RIFE = HERE.parents[1] / 'rife-fused-diagnostic'
BASE = RIFE / 'wide-private/motion-b2-private'
OLD = prep.player.UPGRADE / 'rife-motion-b2-stage-v1'
CASE = '425-1080'
SCENE = 'nia1080'
TAG = '[.rife_motion_b2_425_nia]'


def load(path):
    return json.loads(path.read_text())


def dump(path, data):
    path.write_text(json.dumps(data, indent=2) + '\n')


def clone(source, target):
    subprocess.run(['cp', '--reflink=always', '--preserve=mode,timestamps', source, target], check=True, timeout=30)
    prep.player.need(prep.sha(source) == prep.sha(target), f'copie différente : {target}')


def prepare(out, module):
    arm = load(module / 'arm.json')
    catalog = load(module / 'catalog.json')
    original = load(BASE / 'stage-build-v1.json')
    control = load(BASE / f'gpu-{CASE}-{SCENE}-v1.json')
    prep.player.need(arm['module_sha256'] == prep.sha(Path(arm['module'])) and control['admitted_55db'] and
                     arm['control_module_sha256'] == original['private_module_sha256'], 'RIFE témoin ou Slang différent')
    out.mkdir(parents=True, exist_ok=False)
    models = out / 'models'
    models.mkdir()
    for key, digest in original['models_sha256'].items():
        source = OLD / 'models' / key
        prep.player.need(prep.sha(source) == digest, f'modèle RIFE différent : {key}')
        clone(source, models / key)
    cache = out / CASE / 'cache/vulkan'
    cache.mkdir(parents=True)
    cache_hashes = {}
    for key, info in control['cache_after'].items():
        source = OLD / CASE / 'cache/vulkan' / key
        digest = prep.sha(source)
        prep.player.need(digest == info['sha256'] and (key == 'autotune.tsv' or digest == catalog[key]['sha256']),
                         f'artefact RIFE différent : {key}')
        clone(source, cache / key)
        cache_hashes[key] = digest
    dest = out / CASE / SCENE
    dest.mkdir()
    fixtures = out / 'fixtures'
    fixtures.mkdir()
    fixture = fixtures / (SCENE + '.f16')
    saved_fixture = OLD / CASE / SCENE / 'input.f16'
    prep.player.need(prep.sha(saved_fixture) == original['fixture_sha256'][SCENE], 'fixture RIFE différente')
    clone(saved_fixture, fixture)
    probe = BASE / 'probe-v1.inc'
    prep.player.need(prep.sha(probe) == original['probe_source_sha256'], 'sonde de qualité différente')
    local_probe = out / 'probe.inc'
    source = prep.player.substitute(probe.read_text(), str(OLD), str(out))
    local_probe.write_text(prep.player.substitute(source, '/dev/shm/kirari-rife-wide-cpu-v1/fixtures', str(fixtures)))
    helper_source = (RIFE / 'stage_probe.inc').read_text()
    helpers = out / 'helpers.inc'
    helpers.write_text(helper_source[:helper_source.index('namespace kirari::gpu::vk {')] +
        helper_source[helper_source.index('namespace kirari::gpu::vk::test {'):helper_source.index('TEST_CASE("Diagnostic étage')] +
        '} // namespace kirari::gpu::vk::test\n')
    tests = prep.SRC.parent / 'tests/unit/vk_backend'
    wrapper = out / 'motion.cpp'
    wrapper.write_text(f'#include "{tests / "rife_fused_chain_test.cpp"}"\n#include "{helpers}"\n#include "{local_probe}"\n')
    objects = {}
    for name, source in [('rife_fused_chain_test.cpp', wrapper), ('rife_fused_test.cpp', tests / 'rife_fused_test.cpp')]:
        args = original['commands'][name][:-4]
        obj = out / (name + '.o')
        prep.player.call([*args, '-c', source, '-o', obj], out / (name + '.compile.log'), 120)
        objects[name + '.o'] = str(obj)
    binary = out / 'rife-slang-quality'
    args = [objects.get(Path(arg).name, str(binary) if arg == original['binary'] else arg)
            for arg in original['commands']['link']]
    archive, = [a for a in args if a.endswith('libkirari_vk_backend.a')]
    prep.player.need(prep.sha(Path(archive)) == original['private_archive_sha256'], 'archive B2 différente')
    args[args.index(archive):args.index(archive)] = [str(module / f'{unit}.o') for unit in
        ('net_engine', 'pipeline', 'vulkan_backend', 'rife_fused_engine')]
    prep.player.call(args, out / 'link.log', 120)
    prep.player.call([binary, TAG, '--list-tests'], out / 'list.log', 30)
    dump(out / 'prepared.json', dict(binary=str(binary), binary_sha256=prep.sha(binary), dest=str(dest),
        cache=str(cache), cache_hashes=cache_hashes, fixture_sha256=prep.sha(fixture),
        control_raw_sha256=control['raw_sha256'], module_sha256=arm['module_sha256'], gpu_accessed=False))
    print(f'CPU PASS : {binary}')


def compare(out):
    prepared = load(out / 'prepared.json')
    dest = Path(prepared['dest'])
    base = OLD / CASE / SCENE
    log_path = out / 'capture.log'
    log = log_path.read_text()
    prep.player.need(re.search(r'All tests passed \(122 assertions in 1 test case\)', log) and
        'NVIDIA 620.70.06' in log and '734b8f770247bd1e82eb5a94bb031e31' in log and
        'construit en ' not in log and prep.REFUSAL not in log, 'capture matérielle RIFE différente')
    cache = Path(prepared['cache'])
    files = {path.name: prep.sha(path) for path in cache.iterdir() if path.is_file()}
    driver_name = 'pipelines-10de-2782.bin'
    driver_sha = files.pop(driver_name, None)
    prep.player.need(files == prepared['cache_hashes'], 'un artefact moteur RIFE a changé pendant le passage')
    if driver_sha is not None:
        blob = (cache / driver_name).read_bytes()
        driver, checksum = blob[:-8], blob[-8:]
        header, version, vendor, device = struct.unpack_from('<4I', driver)
        prep.player.need(32 <= header <= len(driver) and (version, vendor, device) == (1, 0x10de, 0x2782) and
            int.from_bytes(checksum, 'little') == prep.fnv(driver), 'cache Vulkan de pipelines invalide')
    rows = {}
    for name, expected in prepared['control_raw_sha256'].items():
        old, new = base / name, dest / name
        prep.player.need(prep.sha(old) == expected and old.stat().st_size == new.stat().st_size, f'capture {name} différente')
        dtype = '<u2' if name.endswith('.rgba16') else '<f2'
        control = np.memmap(old, dtype=dtype, mode='r')
        candidate = np.memmap(new, dtype=dtype, mode='r')
        max_abs = sum_sq = 0.0
        same = 0
        for start in range(0, control.size, 1_000_000):
            end = min(start + 1_000_000, control.size)
            x, y = control[start:end], candidate[start:end]
            prep.player.need(np.isfinite(y).all(), f'valeur non finie : {name}')
            same += int(np.count_nonzero(x.view('<u2') == y.view('<u2')))
            delta = x.astype(np.float64) - y
            max_abs = max(max_abs, float(np.max(np.abs(delta))))
            sum_sq += float(delta @ delta)
        rmse = (sum_sq / control.size) ** 0.5
        rows[name] = dict(count=control.size, identical_codes=same, max_abs=max_abs, rmse=rmse,
                          control_sha256=expected, candidate_sha256=prep.sha(new))
    prep.player.need(rows['input.f16']['max_abs'] == 0, 'entrée différente à la lecture seule')
    dump(out / 'comparison.json', dict(samples=rows, gpu_oracle='capture B2 Vulkan optimisé Nia1080 déjà qualifiée',
         log_sha256=prep.sha(log_path), engine_artifacts_sha256=files, extra_driver_pipeline_cache_sha256=driver_sha))
    print(json.dumps({name: row['rmse'] for name, row in rows.items()}))


def run(out):
    prepared = load(out / 'prepared.json')
    binary = Path(prepared['binary'])
    before = {p.name: prep.sha(p) for p in Path(prepared['cache']).iterdir() if p.is_file()}
    prep.player.need(prep.sha(binary) == prepared['binary_sha256'] and before == prepared['cache_hashes'] and
                     not any(Path(prepared['dest']).iterdir()) and not (out / 'capture.log').exists(), 'prévol qualité différent')
    locks = (Path('/run/user/1000/kirari-banc-zml-1000.lock'), prep.ROOT / 'build/chantier-nvidia/rtx.lock')
    icd = '/usr/share/vulkan/icd.d/nvidia_icd.json'
    env = {**os.environ, 'VK_ICD_FILENAMES': icd, 'VK_DRIVER_FILES': icd}
    with locks[0].open('rb') as primary, locks[1].open('rb') as secondary:
        for lock in (primary, secondary):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with (out / 'capture.log').open('wb') as log:
            subprocess.run([binary, TAG], check=True, timeout=90, env=env, stdout=log, stderr=subprocess.STDOUT)
    compare(out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('prepare', 'run', 'compare'))
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--module', type=Path)
    args = parser.parse_args()
    if args.mode == 'prepare':
        prep.player.need(args.module is not None, 'dossier du module Slang requis')
        prepare(args.work.resolve(), args.module.resolve())
    elif args.mode == 'run':
        run(args.work.resolve())
    else:
        compare(args.work.resolve())
