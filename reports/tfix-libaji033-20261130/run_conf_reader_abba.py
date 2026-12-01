#!/usr/bin/env python3
"""A/B du filtre TFix en lecture 11.5 exacte. Sans --local-authorized, CPU seul."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import tomllib
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BENCH = ROOT / 'build/chantier-nvidia'
UP = BENCH / 'upgrade-11.5-20261130'
SEED = UP / 'combined-11.5'
LAB = HERE / 'conf-product-candidate'
STAGES = {'A': UP / 'cert-exact-stage/stage', 'B': LAB / 'stage'}
MODULE = 'kirari_backend_tensorrt.so'
ORDER = 'ABBABAAB'
LOCKS = (Path('/run/user/1000/kirari-banc-zml-1000.lock'), BENCH / 'rtx.lock')
THERMAL = ['nvidia-smi', '--query-gpu=temperature.gpu,power.draw,clocks.gr,clocks.mem,memory.used',
           '--format=csv,noheader,nounits']
sys.path.insert(0, str(ROOT / 'tools/bench'))
from nvidia_ablation_e2e import presentation_evidence, player_environment  # noqa: E402
from tfix_native import nsys_window_profile as nodes  # noqa: E402


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def load(path):
    return json.loads(path.read_text())


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def check_manifest(path):
    subprocess.run(['sha256sum', '--check', '--quiet', str(path)], cwd=path.parent, check=True)


def integrated_gate(path):
    check_manifest(path / 'evidence.sha256')
    suites = ET.parse(path / 'hardware.xml').getroot().findall('testsuite')
    require((path / 'run.exit').read_text().strip() == '0' and len(suites) == 1, 'test intégré absent ou rouge')
    suite = suites[0]
    cases = suite.findall('testcase')
    require(all(suite.get(k) == '0' for k in ('errors', 'failures', 'skipped')) and len(cases) == 1 and
            cases[0].get('status') == 'run' and 'TemporalFix Strong fusionné' in cases[0].get('name', '') and
            '[.tfix_fused]' in suite.find('./properties/property[@name="filters"]').get('value'),
            'test intégré historique ≥52 dB non prouvé sans saut')
    for name in ('stage-before.log', 'stage-after.log'):
        require(f'{LAB / "stage" / MODULE}: OK' in (path / name).read_text(), 'module du test intégré non authentifié')
    return {'assertions': int(suite.get('tests')), 'seconds': float(suite.get('time')), 'junit_sha256': sha(path / 'hardware.xml')}


def probe_gate(path):
    check_manifest(path / 'results.sha256')
    codes = dict(row.split('\t') for row in (path / 'exit-codes.tsv').read_text().splitlines())
    required = ('partial-probe', 'partial-oracle', 'memcheck', 'racecheck', 'synccheck', 'initcheck',
                'production-probe', 'production-oracle')
    require(all(codes.get(k) == '0' for k in required), 'parité GPU isolée ou sanitizer incomplet')
    for kind in ('partial', 'production'):
        require(load(path / kind / 'verification.json')['matches_cpu_fma_words'] is True,
                f'parité GPU isolée absente : {kind}')
    return sha(path / 'results.sha256')


def cache_snapshot(cache):
    # libplacebo réécrit shaders.cache à la fermeture ; il est réamorcé à part avant chaque bras.
    paths = sorted(p for directory in ('engines', 'modeles') for p in (cache / directory).rglob('*'))
    require(not any(p.is_symlink() for p in paths), 'cache de mesure avec lien externe')
    return {str(p.relative_to(cache)): sha(p) for p in paths if p.is_file()}


def seed_information():
    stage = load(STAGES['A'].parent / 'stage-proof.json')
    link = load(LAB / 'link/proof.json')
    fixture = load(SEED / 'fixture.json')
    recorded = load(SEED / 'warm.command.json')
    warm = load(SEED / 'warm.result.json')
    require(link['distributable'] is False and link['other_archive_members_identical'] == 37 and
            link['stock_module_sha256'] == fixture['module_sha256'] == stage['binaries'][MODULE]['sha256'] and
            link['candidate_module_sha256'] != link['stock_module_sha256'], 'preuve de reliaison un-membre invalide')
    for group in ('binaries', 'vendor', 'models'):
        for name, meta in stage[group].items():
            rel = Path('models', name) if group == 'models' else Path(name)
            a, b = (STAGES[arm] / rel for arm in 'AB')
            reference = meta['sha256'] if isinstance(meta, dict) else meta
            require(sha(a) == reference, f'A invalide : {rel}')
            if rel == Path(MODULE):
                require(sha(b) == link['candidate_module_sha256'], 'module B invalide')
            else:
                require(a.resolve() == b.resolve() or sha(b) == reference, f'A/B divergents : {rel}')
    argv = recorded['argv']
    require(argv[:3] == [str(STAGES['A'] / 'kirari'), 'play', fixture['video']] and
            {'--start=220', '--seconds=45', '--rife=7', '--work-height=1080', '--present=wayland',
             '--motion=rife', '--no-scene-map', '--span-native', '--sdr', '--trt-cache-only'} <= set(argv),
            'recette warm 1080p modifiée')
    require(sha(Path(fixture['video'])) == fixture['sha256'], 'vidéo différente')
    for flag, digest in (('--model=', 'span_sha256'), ('--rife-model=', 'rife_sha256')):
        path = Path(next(v[len(flag):] for v in argv if v.startswith(flag)))
        require(sha(path) == fixture[digest], f'modèle différent : {flag}')
    cache = SEED / 'profil/.cache/kirari'
    state = cache_snapshot(cache)
    plans = {Path(k).name: v for k, v in state.items() if Path(k).suffix == '.engine'}
    require(len(plans) == 11 and plans == recorded['cache_before'] == warm['cache_before'] == warm['cache_after'] and
            warm['cache_only'] is True and warm['grade'] is False and warm['presentation_exact']['validation'] == [],
            'cache de référence régénéré, incomplet ou non qualifié')
    for name, digest in plans.items():
        engine = cache / 'engines' / name
        sidecar = engine.with_suffix('.engine.sha256').read_text().split()
        require(sidecar[:2] == [digest, str(engine.stat().st_size)], f'attestation plan invalide : {name}')
    settings = (SEED / 'settings-warm/play.toml').read_text()
    config = tomllib.loads(settings)
    require(config['grade']['enabled'] is False and config['image']['temporal_fix'] == 'light' and
            config['image']['temporal_fix_full'] is False, 'configuration du grade/TemporalFix différente')
    return argv, cache, state, plans, settings, warm, fixture, link


def reader_argv(reference, stage, settings, base, seconds):
    substitutions = {'--data-dir=': settings, '--stats=': base.with_suffix('.tsv'),
                     '--bench-out=': base.with_suffix('.toml'), '--seconds=': seconds}
    return [str(stage / 'kirari'), *(next((f'{k}{v}' for k, v in substitutions.items() if arg.startswith(k)), arg)
                                      for arg in reference[1:])]


def assess(base, plans, warm, seconds):
    log = base.with_suffix('.log').read_text()
    reading = tomllib.loads(base.with_suffix('.toml').read_text())
    presented = presentation_evidence(base)
    actual = set(re.findall(r'moteur en cache (aji-v3-[0-9a-f]{64}\.engine)', log))
    require(actual == set(plans) and 'plans en cache uniquement, constructeur désactivé' in log and
            not re.search(r'DeviceLost|lecture sans elle|RIFE à la place|\[prepare\].*construction de', log, re.I),
            f'{base.name}: plans différents, repli ou reconstruction')
    require('backend tensorrt (NVIDIA GeForce RTX 4070 Ti) depuis stage/' + MODULE in log and
            'TensorRT 110500 sur NVIDIA GeForce RTX 4070 Ti' in log and
            'stabilisation temporelle light fusionnée :' in log and 'réseau à demi-taille' in log and
            'RIFE natif repris du verdict gardé' in log and re.search(r'\] SDR output\s*$', log, re.M) is not None and
            'grade avant le warp : 0 images sources gradées' in log, f'{base.name}: recette non confirmée')
    require((reading['engine'], reading['span_variant'], reading['work_height'], reading['rife_model']) ==
            ('tensorrt', 'FP16 native', 1080, 'rife_v4.25.onnx'), f'{base.name}: moteur ou format différent')
    require(not presented['validation'] and presented['screen_hz'] is not None and abs(presented['screen_hz'] - 165) <= .5 and
            abs(presented['first_pts_us'] - warm['presentation_exact']['first_pts_us']) <= 42_000 and
            abs(presented['media_span_us'] - seconds * 1e6) <= 250_000,
            f'{base.name}: surface 165 Hz, couverture Wayland ou fenêtre PTS non conforme')
    stages = [s for s in reading['gpu_stage'] if s['name'] == 'TemporalFix fusionné fenêtre 1920×1080']
    require(len(stages) == 1 and stages[0]['count'] >= seconds * 15, f'{base.name}: mesures TFix insuffisantes')
    window = stages[0]
    return {'window_ms': {'p50': window['median_ms'], 'p95': window['p95_ms'], 'p99': None, 'n': window['count']},
            'screen': presented, 'plans': sorted(actual)}


def parse_trace(base):
    # Le parseur versionné reconnaît l'ancre stock. Seul son nom varie dans B.
    original = nodes.anchor
    try:
        nodes.anchor = lambda name: original(name.replace('::conf_kernel_separable(', '::conf_kernel('))
        result = nodes.analyze(base.with_suffix('.sqlite'))
    finally:
        nodes.anchor = original
    require(result['windows_complete'] >= 100 and not result['windows_incomplete'] and
            result['streams_per_window'] == [1] and len(result['node_counts']) == 1,
            f'{base.name}: groupes de trace incomplets ou hétérogènes')
    expected_kernel = '::conf_kernel_separable(' if base.name.endswith('-B') else '::conf_kernel('
    require(any(expected_kernel in k['name'] for k in result['stages']['conf_prepare']['kernels']),
            f'{base.name}: noyau de confiance autre que le bras attendu')
    return result


def thermal_record(path):
    samples = []
    for line in path.read_text().splitlines():
        try:
            fields = [float(v.strip()) for v in line.split(',')]
        except ValueError:
            continue
        if len(fields) == 5:
            samples.append(fields)
    require(len(samples) >= 3, f'télémétrie GPU insuffisante : {path.name}')
    return dict(zip(('temperature_c', 'power_w', 'graphics_mhz', 'memory_mhz', 'vram_mib'),
                    (statistics.median(col) for col in zip(*samples))))


def run_process(argv, base, env, seconds, trace=False):
    command = argv
    if trace:
        command = ['nsys', 'profile', '--trace=cuda,nvtx', '--sample=none', '--cpuctxsw=none',
                   '--cuda-graph-trace=node', f'--output={base}', *argv]
    save(base.with_suffix('.command.json'), {'argv': command, 'LD_LIBRARY_PATH': env['LD_LIBRARY_PATH']})
    with base.with_suffix('.thermal.csv').open('wb') as thermal, base.with_suffix('.log').open('wb') as log:
        monitor = subprocess.Popen([*THERMAL, '--loop=1'], stdout=thermal, stderr=subprocess.STDOUT)
        try:
            status = subprocess.run(['timeout', '-k', '8s', f'{seconds + 35}s', *command], cwd=base.parent, env=env,
                                    stdout=log, stderr=subprocess.STDOUT)
            base.with_suffix('.exit').write_text(f'{status.returncode}\n')
            status.check_returncode()
        finally:
            monitor.terminate()
            try:
                monitor.wait(timeout=3)
            except subprocess.TimeoutExpired:
                monitor.kill()
                monitor.wait(timeout=3)
    if trace:
        subprocess.run(['nsys', 'export', '--type=sqlite', f'--output={base.with_suffix(".sqlite")}',
                        str(base.with_suffix('.nsys-rep'))], timeout=30, check=True)


def summarize(rows):
    rounds = []
    for i in range(0, len(rows), 4):
        group = rows[i:i+4]
        require(''.join(r['arm'] for r in group) in ('ABBA', 'BAAB'), 'ordre A/B non équilibré')
        arms = {arm: [r for r in group if r['arm'] == arm] for arm in 'AB'}
        pts = [set(r['screen']['confirmed_pts']) for r in group]
        common = len(set.intersection(*pts)) / min(map(len, pts))
        stats = {}
        for arm, values in arms.items():
            stats[arm] = {key: statistics.median([r['window_ms'][key] for r in values]) for key in ('p50', 'p95')}
            stats[arm].update({key: statistics.median([r['screen'][key] for r in values]) for key in
                               ('visible_fps', 'visible_p50_ms', 'visible_p95_ms', 'visible_p99_ms', 'dropped', 'missing')})
            stats[arm].update({key: statistics.median([r['thermal'][key] for r in values]) for key in
                               ('temperature_c', 'power_w', 'graphics_mhz', 'memory_mhz', 'vram_mib')})
        a, b = stats['A'], stats['B']
        thermals = abs(a['temperature_c'] - b['temperature_c']) <= 3 and abs(b['graphics_mhz'] / a['graphics_mhz'] - 1) <= .05
        rounds.append({'A': a, 'B': b, 'confirmed_pts_intersection_fraction': common,
                       'confirmed_pts_identical': all(p == pts[0] for p in pts),
                       'absent_feedback_or_content_not_claimed_equal': True,
                       'thermals_comparable': thermals, 'comparable': thermals and common >= .90,
                       'window_delta_pct': {k: 100 * (b[k] / a[k] - 1) for k in ('p50', 'p95')}})
    return rounds


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--local-authorized', type=Path, metavar='NEW_OUT', help='acquérir les deux verrous et lancer ABBA/BAAB')
    p.add_argument('--diagnostic-nsys', action='store_true', help='ajouter ABBA nodes de 8 s (p99 fenêtre et confiance, diagnostic)')
    a = p.parse_args()
    require(not a.diagnostic_nsys or a.local_authorized is not None, 'diagnostic réservé au créneau GPU')
    argv, source_cache, cache_state, plans, settings, warm, fixture, link = seed_information()
    evidence = {'video': fixture, 'link': link, 'plans': plans,
                'gpu_probe_sha256': probe_gate(HERE / 'conf-probe-ready-20261130/gpu'),
                'historic_52db': integrated_gate(LAB / 'qualification-run'), 'recipe': argv, 'order': ORDER,
                'shader_seed_sha256': sha(source_cache / 'shaders.cache')}
    if a.local_authorized is None:
        print(json.dumps({'cpu_preflight_only': True, 'plans': len(plans), 'assets': len(cache_state),
                          'historic_52db': evidence['historic_52db'], 'order': ORDER}, ensure_ascii=False))
        return
    out = a.local_authorized.resolve()
    require(out.parent == HERE and out.name.startswith('conf-reader-abba-') and not out.exists(), 'sortie hors rapport ou déjà présente')
    require(shutil.disk_usage(HERE).free >= 256 * 1024**2, 'moins de 256 Mio libres pour preuves et traces')
    locks = [path.open('rb') for path in LOCKS]
    for lock in locks:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for process in ('kirari', 'trtexec', 'nvcc', 'nsys'):
        require(subprocess.run(['pgrep', '-x', process], stdout=subprocess.DEVNULL).returncode == 1,
                f'poste non isolé : {process}')
    out.mkdir(mode=0o700)
    save(out / 'identity.json', evidence)
    env0 = player_environment(out)
    cache = Path(env0['XDG_CACHE_HOME']) / 'kirari'
    cache.parent.mkdir(parents=True)
    subprocess.run(['cp', '-a', '--reflink=always', str(source_cache), str(cache)], check=True)
    require(cache_snapshot(cache) == cache_state, 'cache isolé différent après reflink')
    rows, traces = [], []
    series = [(f'{i+1:02d}-{arm}', arm, 45, False) for i, arm in enumerate(ORDER)]
    if a.diagnostic_nsys:
        series += [(f'nsys-{i+1:02d}-{arm}', arm, 8, True) for i, arm in enumerate('ABBA')]
    for tag, arm, seconds, trace in series:
        base = out / tag
        data = out / f'settings-{tag}'
        data.mkdir()
        shutil.copyfile(source_cache / 'shaders.cache', cache / 'shaders.cache')
        require(sha(cache / 'shaders.cache') == evidence['shader_seed_sha256'], 'cache de shaders de départ modifié')
        shutil.copyfile(SEED / 'settings-warm/settings.toml', data / 'settings.toml')
        (data / 'play.toml').write_text(re.sub(r'^install_dir = .*$', f'install_dir = "{data / "moteurs"}"', settings, flags=re.M))
        env = dict(env0, LD_LIBRARY_PATH=str(STAGES[arm]))
        run_process(reader_argv(argv, STAGES[arm], data, base, seconds), base, env, seconds, trace)
        require(cache_snapshot(cache) == cache_state, f'{tag} : cache privé modifié')
        result = dict(arm=arm, tag=tag, thermal=thermal_record(base.with_suffix('.thermal.csv')),
                      **assess(base, plans, warm, seconds))
        if trace:
            result['nodes'] = parse_trace(base)
            traces.append(result)
        else:
            rows.append(result)
        save(base.with_suffix('.result.json'), result)
        print(f'{tag} : fenêtre {result["window_ms"]["p50"]:.4f} ms, Wayland {result["screen"]["visible_fps"]:.2f} i/s', flush=True)
    require(cache_snapshot(source_cache) == cache_state, 'cache historique modifié pendant la série')
    rounds = summarize(rows)
    report = {'comparability_passed': all(x['comparable'] for x in rounds), 'rounds': rounds,
              'unprofiled_runs': rows, 'profiled_diagnostic_only': traces,
              'promotion_not_decided': True}
    if traces:
        report['diagnostic_conf_p50_gain_pct'] = 100 * (1 - statistics.median(
            [t['nodes']['stages']['conf_prepare']['span']['p50_us'] for t in traces if t['arm'] == 'B']) /
            statistics.median([t['nodes']['stages']['conf_prepare']['span']['p50_us'] for t in traces if t['arm'] == 'A']))
    save(out / 'report.json', report)
    require(report['comparability_passed'], 'température, fréquences ou recouvrement PTS insuffisants')


if __name__ == '__main__':
    main()
