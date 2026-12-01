#!/usr/bin/env python3
"""Voie privée p99 fenêtre TFix, sans profileur ni changement d'ABI."""
import argparse
from contextlib import ExitStack
import fcntl
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import statistics
import subprocess

import run_conf_reader_abba as bench
from run_conf_reader_nsys import verified_abba

BUILD = bench.UP / 'build'
BACKEND = 'src/gpu/cuda/backend'
OBJECT = f'{BACKEND}/CMakeFiles/kirari_backend_tensorrt.dir/gpu_timing.cpp.o'
MODULE = f'{BACKEND}/{bench.MODULE}'
ARCHIVE = f'{BACKEND}/libkirari_backend_tensorrt_kernels.a'
SOURCE = bench.UP / 'src' / BACKEND / 'gpu_timing.cpp'
SOURCE_SHA = '1d8e2e10985c97262f7ac56fd7e4af3bfba623772638e861400d834a738b7dec'
PATCH = bench.HERE / 'window_p99_timing.patch'
CANDIDATE_ARCHIVE = bench.LAB / 'link/libkirari_backend_tensorrt_kernels.a'
MARKER = re.compile(r'profil GPU · TemporalFix fusionné fenêtre 1920×1080 :[^\n]*'
                    r'\[tfix-p99\] p99_ms=(\d+\.\d+) seen=(\d+) kept=(\d+)')
DISK_BUDGET = 20 * 1024**2


def commands(out):
    bench.require(bench.sha(SOURCE) == SOURCE_SHA, 'source gpu_timing 11.5 non authentifiée')
    rows = [r for r in bench.load(BUILD / 'compile_commands.json')
            if r.get('output') in (OBJECT, str(BUILD / OBJECT))]
    bench.require(len(rows) == 1 and Path(rows[0]['directory']) == BUILD and Path(rows[0]['file']) == SOURCE,
                  'commande C++ Release non unique ou source différente')
    compile = shlex.split(rows[0]['command'])
    bench.require(compile[0] == '/usr/bin/c++' and compile.count(str(SOURCE)) == compile.count(OBJECT) == 1 and
                  '-DNDEBUG' in compile and '-O3' in compile and compile[compile.index(OBJECT) - 1] == '-o',
                  'commande de compilation inattendue')
    compile[compile.index(str(SOURCE))] = str(out / 'gpu_timing.cpp')
    compile[compile.index(OBJECT)] = str(out / 'gpu_timing.cpp.o')
    compile.insert(1, f'-I{bench.HERE}')
    ninja = Path('/home/ta2b/.local/bin/ninja')
    lines = subprocess.check_output([str(ninja), '-C', str(BUILD), '-t', 'commands', MODULE], text=True).splitlines()
    link = shlex.split(lines[-1])
    bench.require(link[:3] == [':', '&&', '/usr/bin/c++'] and link[-2:] == ['&&', ':'], 'commande de lien inattendue')
    link = link[2:-2]
    dep = f'-Wl,--dependency-file={BACKEND}/CMakeFiles/kirari_backend_tensorrt.dir/link.d'
    bench.require(all(link.count(item) == 1 for item in (OBJECT, MODULE, ARCHIVE, dep)) and
                  link[link.index(MODULE) - 1] == '-o', 'entrées du relink non uniques')
    link[link.index(OBJECT)] = str(out / 'gpu_timing.cpp.o')
    return compile, link, dep


def parse_p99(log, previous_count):
    found = MARKER.findall(log)
    bench.require(len(found) == 1, 'résumé p99 de fenêtre manquant ou ambigu')
    p99, seen, kept = float(found[0][0]), int(found[0][1]), int(found[0][2])
    bench.require(math.isfinite(p99) and p99 > 0 and seen == kept and previous_count <= seen <= previous_count + 16,
                  'mesures de fenêtre non finies, échantillonnées ou incohérentes avec les événements en vol')
    return {'p99_ms': p99, 'seen': seen, 'kept': kept}


def check_disk(out, reserve=0):
    reflinks = [out / 'profil/.cache/kirari' / folder for folder in ('engines', 'modeles')]
    reflinks += [out / arm / 'stage' / name for arm in 'AB' for name in ('kirari', 'kirari_backend_vulkan.so')]
    size = sum(p.stat().st_size for p in out.rglob('*') if not p.is_symlink() and p.is_file() and
               not any(p.is_relative_to(q) for q in reflinks))
    bench.require(size + reserve <= DISK_BUDGET, f'budget de preuves 20 Mio dépassé ou réserve insuffisante : {size} octets')
    return size


def mem_stages(out, proof, stack):
    compile, link, dep = commands(out)
    subprocess.run(['patch', '--batch', '--fuzz=0', '-o', str(out / 'gpu_timing.cpp'), str(SOURCE), str(PATCH)], check=True)
    bench.save(out / 'compile.command.json', compile)
    with (out / 'compile.log').open('wb') as log:
        subprocess.run(compile, cwd=BUILD, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=30)
    obj = out / 'gpu_timing.cpp.o'
    bench.require(obj.stat().st_size < 2 * 1024**2, 'objet d’instrumentation trop grand')
    result, identities = {}, {}
    for arm, archive, key in (('A', BUILD / ARCHIVE, 'stock_archive_sha256'),
                              ('B', CANDIDATE_ARCHIVE, 'candidate_archive_sha256')):
        bench.require(bench.sha(archive) == proof[key], f'archive CUDA du bras {arm} différente')
        fd = os.memfd_create(f'kirari-tfix-p99-{arm}', os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
        stack.callback(os.close, fd)
        target = Path(f'/proc/self/fd/{fd}')
        args = [str(target) if arg == MODULE else str(archive) if arg == ARCHIVE else
                f'-Wl,--dependency-file={out / (arm + "-link.d")}' if arg == dep else arg for arg in link]
        bench.save(out / f'{arm}-link.command.json', args)
        with (out / f'{arm}-link.log').open('wb') as log:
            subprocess.run(args, cwd=BUILD, pass_fds=(fd,), stdout=log, stderr=subprocess.STDOUT, check=True, timeout=90)
        bench.require(os.pread(fd, 4, 0) == b'\x7fELF' and os.fstat(fd).st_size <= 80 * 1024**2, 'ELF volatile inattendu')
        fcntl.fcntl(fd, fcntl.F_ADD_SEALS, fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_WRITE | fcntl.F_SEAL_SEAL)
        stage = out / arm / 'stage'
        stage.mkdir(parents=True)
        for entry in bench.STAGES[arm].iterdir():
            if entry.name == bench.MODULE:
                (stage / entry.name).symlink_to(target)
            elif entry.name in ('kirari', 'kirari_backend_vulkan.so'):
                subprocess.run(['cp', '-a', '--reflink=always', str(entry), str(stage / entry.name)], check=True)
            else:
                (stage / entry.name).symlink_to(entry)
        result[arm] = (stage, fd)
        identities[arm] = {'module_sha256': bench.sha(target), 'volatile_bytes': os.fstat(fd).st_size, 'archive_sha256': proof[key]}
    bench.save(out / 'instrumentation.json', {'object_sha256': bench.sha(obj), 'source_sha256': SOURCE_SHA,
                                             'patch_sha256': bench.sha(PATCH), 'arms': identities, 'distributable': False})
    return result


def summarize_p99(rows):
    rounds = bench.summarize(rows)
    for i, cycle in enumerate(rounds):
        samples = rows[i*4:i*4+4]
        for arm in 'AB':
            cycle[arm]['window_p99_ms'] = statistics.median(r['window_ms']['p99_ms'] for r in samples if r['arm'] == arm)
        cycle['window_delta_pct']['p99'] = 100 * (cycle['B']['window_p99_ms'] / cycle['A']['window_p99_ms'] - 1)
    return rounds


def run_window(previous, out, proof, earlier_sha, seconds, cycles):
    bench.require(out.parent == bench.HERE and out.name.startswith('conf-window-p99-') and not out.exists(), 'dossier neuf attendu')
    bench.require(shutil.disk_usage(out.parent).free >= 256 * 1024**2 and hasattr(os, 'memfd_create'),
                  'Linux memfd et au moins 256 Mio libres requis pour le lancement privé')
    with ExitStack() as stack:
        for path in bench.LOCKS:
            lock = stack.enter_context(path.open('rb'))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name in ('kirari', 'nvcc', 'trtexec', 'nsys'):
            bench.require(subprocess.run(['pgrep', '-x', name], stdout=subprocess.DEVNULL).returncode == 1,
                          f'poste non isolé : {name}')
        argv, original, cache_state, plans, settings, warm, fixture, link = bench.seed_information()
        bench.require((argv, plans, fixture, link) == (proof['recipe'], proof['plans'], proof['video'], proof['link']),
                      'recette différente de l’ABBA non instrumentée')
        out.mkdir(mode=0o700)
        stages = mem_stages(out, link, stack)
        env0 = bench.player_environment(out)
        cache = Path(env0['XDG_CACHE_HOME']) / 'kirari'
        cache.parent.mkdir(parents=True)
        subprocess.run(['cp', '-a', '--reflink=always', str(original), str(cache)], check=True)
        bench.require(bench.cache_snapshot(cache) == cache_state, 'cache isolé différent')
        rows = []
        for i, arm in enumerate(bench.ORDER[:4 * cycles], 1):
            check_disk(out, reserve=3 * 1024**2)
            stage, fd = stages[arm]
            base = out / f'{i:02d}-{arm}'
            data = out / f'settings-{base.name}'
            data.mkdir()
            shutil.copyfile(original / 'shaders.cache', cache / 'shaders.cache')
            bench.require(bench.sha(cache / 'shaders.cache') == proof['shader_seed_sha256'], 'shader de départ divergent')
            shutil.copyfile(bench.SEED / 'settings-warm/settings.toml', data / 'settings.toml')
            (data / 'play.toml').write_text(re.sub(r'^install_dir = .*$', f'install_dir = "{data / "moteurs"}"', settings, flags=re.M))
            cmd = bench.reader_argv(argv, stage, data, base, seconds)
            env = dict(env0, LD_LIBRARY_PATH=str(stage))
            bench.save(base.with_suffix('.command.json'), {'argv': cmd, 'LD_LIBRARY_PATH': str(stage)})
            with base.with_suffix('.log').open('wb') as log, base.with_suffix('.thermal.csv').open('wb') as thermal:
                monitor = subprocess.Popen([*bench.THERMAL, '--loop=1'], stdout=thermal, stderr=subprocess.STDOUT)
                try:
                    status = subprocess.run(['timeout', '-k', '8s', f'{seconds + 35}s', *cmd], pass_fds=(fd,), cwd=out, env=env,
                                            stdout=log, stderr=subprocess.STDOUT)
                    base.with_suffix('.exit').write_text(f'{status.returncode}\n')
                    status.check_returncode()
                finally:
                    monitor.kill()
                    monitor.wait(timeout=3)
            bench.require(bench.cache_snapshot(cache) == cache_state, 'cache plan/poids modifié')
            row = dict(arm=arm, tag=base.name, thermal=bench.thermal_record(base.with_suffix('.thermal.csv')),
                       **bench.assess(base, plans, warm, seconds))
            row['window_ms'].update(parse_p99(base.with_suffix('.log').read_text(), row['window_ms']['n']))
            rows.append(row)
            bench.save(base.with_suffix('.result.json'), row)
            check_disk(out)
        rounds = summarize_p99(rows)
        bench.require(bench.sha(previous / 'report.json') == earlier_sha, 'témoin non instrumenté modifié')
        bench.save(out / 'report.json', {'rounds': rounds, 'runs': rows, 'unprofiled': True,
                                        'seconds_per_arm': seconds, 'cycles': cycles, 'short_screening': seconds < 45,
                                        'previous_report_sha256': earlier_sha, 'promotion_not_decided': True})
        check_disk(out)
        bench.require(all(c['comparable'] for c in rounds), 'ABBA p99 non comparable')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--local-authorized', type=Path, metavar='NEW_OUT', help='compile, relie en RAM et lance seulement sur créneau dédié')
    p.add_argument('--previous', type=Path, default=bench.HERE / 'conf-reader-abba-20261130')
    p.add_argument('--seconds', type=int, choices=(8, 15, 45), default=8, help='secondes média par bras (tri court par défaut)')
    p.add_argument('--cycles', type=int, choices=(1, 2), default=1, help='un ABBA par défaut, BAAB de confirmation sur demande')
    a = p.parse_args()
    if a.local_authorized is None:
        commands(bench.HERE / 'conf-window-p99-dry-run')
        subprocess.run(['patch', '--dry-run', '--fuzz=0', str(SOURCE), str(PATCH)], check=True)
        print(json.dumps({'planned_objects': 1, 'planned_cuda_compilations': 0, 'persistent_modules': 0,
                          'planned_media_seconds': a.seconds * a.cycles * 4, 'gpu_started': False}))
        return
    previous = a.previous.resolve()
    proof, _, previous_sha = verified_abba(previous)
    run_window(previous, a.local_authorized.resolve(), proof, previous_sha, a.seconds, a.cycles)


if __name__ == '__main__':
    main()
