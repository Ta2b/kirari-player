#!/usr/bin/env python3
"""Diagnostic Nsight ABBA 4×8 s après ABBA non profilée terminée et vérifiée."""
import argparse
from contextlib import ExitStack
import fcntl
import json
from pathlib import Path
import re
import shutil
import statistics
import subprocess

import run_conf_reader_abba as bench

ORDER = 'ABBA'
SECONDS = 8
MIN_CONF_GAIN_PCT = 5.0


def verified_abba(prior):
    report_path = prior / 'report.json'
    bench.require(report_path.is_file(), 'rapport ABBA final absent : attendre la fin du passage non profilé')
    identity = bench.load(prior / 'identity.json')
    report = bench.load(report_path)
    rows = report['unprofiled_runs']
    bench.require(identity['order'] == bench.ORDER and ''.join(x['arm'] for x in rows) == bench.ORDER and
                  report['comparability_passed'] is True and report['promotion_not_decided'] is True,
                  'série non profilée incomplète ou non comparable')
    for i, row in enumerate(rows, 1):
        arm = row['arm']
        base = prior / f'{i:02d}-{arm}'
        command = bench.load(base.with_suffix('.command.json'))
        expected = bench.reader_argv(identity['recipe'], bench.STAGES[arm], prior / f'settings-{base.name}', base, 45)
        bench.require(row['tag'] == base.name and (base.with_suffix('.exit')).read_text().strip() == '0' and
                      row == bench.load(base.with_suffix('.result.json')) and command['argv'] == expected and
                      command['LD_LIBRARY_PATH'] == str(bench.STAGES[arm]), f'preuve du passage {base.name} incohérente')
    rounds = bench.summarize(rows)
    bench.require(rounds == report['rounds'] and len(rounds) == 2 and all(r['comparable'] for r in rounds),
                  'cycles ABBA/BAAB non comparables à la revérification')
    return identity, rounds, bench.sha(report_path)


def diagnostic_summary(rows, direct):
    bench.require(''.join(r['arm'] for r in rows) == ORDER, 'diagnostic incomplet ou autre que ABBA')
    bench.require(len({tuple(r['nodes']['node_counts']) for r in rows}) == 1,
                  'la topologie du graphe GPU diffère entre les passages')
    by_arm = {}
    for arm in 'AB':
        values = [r['nodes'] for r in rows if r['arm'] == arm]
        by_arm[arm] = {stage: {p: statistics.median(f(v)[p] for v in values) for p in ('p50_us', 'p95_us', 'p99_us')}
                       for stage, f in (('window_span', lambda v: v['window_span']),
                                        ('conf_prepare', lambda v: v['stages']['conf_prepare']['span']))}
    conf = [r['nodes']['stages']['conf_prepare']['span']['p50_us'] for r in rows]
    # Les deux A encadrent les B ; interpolation de dérive linéaire, gain requis dans les deux B.
    local_a = [(2 * conf[0] + conf[3]) / 3, (conf[0] + 2 * conf[3]) / 3]
    gains = [100 * (1 - b / a) for a, b in zip(local_a, conf[1:3])]
    comparable = bench.summarize(rows)[0]
    return {'kind': 'diagnostic Nsight nodes ; pas de mesure non profilée du p99 GPU', 'profiled_us': by_arm,
            'conf_gain_pct_each_B_vs_bracketing_A': gains, 'minimum_conf_gain_pct': MIN_CONF_GAIN_PCT,
            'diagnostic_comparable': comparable['comparable'], 'comparability_details': comparable,
            'conf_gate_passed': comparable['comparable'] and all(g >= MIN_CONF_GAIN_PCT for g in gains),
            'direct_no_observed_window_regression': all(all(x <= 0 for x in r['window_delta_pct'].values()) for r in direct),
            'promotion_not_decided': True}


def run(prior, out, identity, direct, report_sha):
    bench.require(out.parent == bench.HERE and out.name.startswith('conf-reader-nsys-') and not out.exists(),
                  'dossier diagnostic neuf sous le rapport, préfixe conf-reader-nsys- requis')
    bench.require(shutil.disk_usage(bench.HERE).free >= 256 * 1024**2 and shutil.which('nsys'),
                  'Nsight Systems manquant ou moins de 256 Mio libres')
    with ExitStack() as stack:
        for path in bench.LOCKS:
            lock = stack.enter_context(path.open('rb'))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for process in ('kirari', 'trtexec', 'nvcc', 'nsys'):
            bench.require(subprocess.run(['pgrep', '-x', process], stdout=subprocess.DEVNULL).returncode == 1,
                          f'poste non isolé : {process}')
        argv, original, cache_state, plans, settings, warm, fixture, link = bench.seed_information()
        cache_prior = prior / 'profil/.cache/kirari'
        bench.require(argv == identity['recipe'] and plans == identity['plans'] and fixture == identity['video'] and
                      link == identity['link'] and bench.sha(original / 'shaders.cache') == identity['shader_seed_sha256'] and
                      bench.cache_snapshot(cache_prior) == cache_state, 'identité ou cache du passage non profilé a changé')
        bench.require(bench.probe_gate(bench.HERE / 'conf-probe-ready-20261130/gpu') == identity['gpu_probe_sha256'] and
                      bench.integrated_gate(bench.LAB / 'qualification-run') == identity['historic_52db'], 'portes de parité changées')
        out.mkdir(mode=0o700)
        bench.save(out / 'identity.json', {'from_abba': str(prior), 'unprofiled_report_sha256': report_sha,
                                          'trace_order': ORDER, 'trace_seconds': SECONDS, 'identity': identity})
        env0 = bench.player_environment(out)
        cache = Path(env0['XDG_CACHE_HOME']) / 'kirari'
        cache.parent.mkdir(parents=True)
        subprocess.run(['cp', '-a', '--reflink=always', str(cache_prior), str(cache)], check=True)
        bench.require(bench.cache_snapshot(cache) == cache_state, 'cache du diagnostic différent après reflink')
        rows = []
        for i, arm in enumerate(ORDER, 1):
            base = out / f'nsys-{i:02d}-{arm}'
            data = out / f'settings-{base.name}'
            data.mkdir()
            shutil.copyfile(original / 'shaders.cache', cache / 'shaders.cache')
            bench.require(bench.sha(cache / 'shaders.cache') == identity['shader_seed_sha256'], 'cache shader initial divergent')
            shutil.copyfile(bench.SEED / 'settings-warm/settings.toml', data / 'settings.toml')
            (data / 'play.toml').write_text(re.sub(r'^install_dir = .*$', f'install_dir = "{data / "moteurs"}"', settings, flags=re.M))
            env = dict(env0, LD_LIBRARY_PATH=str(bench.STAGES[arm]))
            bench.run_process(bench.reader_argv(argv, bench.STAGES[arm], data, base, SECONDS), base, env, SECONDS, trace=True)
            bench.require(bench.cache_snapshot(cache) == cache_state, f'{base.name} : cache du diagnostic modifié')
            row = dict(arm=arm, tag=base.name, thermal=bench.thermal_record(base.with_suffix('.thermal.csv')),
                       nodes=bench.parse_trace(base), **bench.assess(base, plans, warm, SECONDS))
            rows.append(row)
            bench.save(base.with_suffix('.result.json'), row)
            print(f'{base.name}: {row["nodes"]["windows_complete"]} fenêtres complètes', flush=True)
        bench.require(bench.cache_snapshot(cache_prior) == cache_state and bench.sha(prior / 'report.json') == report_sha,
                      'preuve ou cache du passage non profilé modifié')
        report = dict(diagnostic_summary(rows, direct), traced_runs=rows, nonprofiled_rounds=direct)
        bench.save(out / 'report.json', report)
        print(json.dumps({k: report[k] for k in ('diagnostic_comparable', 'conf_gate_passed',
                                               'conf_gain_pct_each_B_vs_bracketing_A')}, ensure_ascii=False))
        bench.require(report['diagnostic_comparable'], 'diagnostic non comparable ; traces conservées')
        return 0 if report['conf_gate_passed'] else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('abba', type=Path, help='dossier du passage non profilé terminé')
    parser.add_argument('--local-authorized', type=Path, metavar='NEW_OUT', help='réserve les verrous et exécute les seules traces')
    args = parser.parse_args()
    prior = args.abba.resolve()
    bench.require(prior.parent == bench.HERE and prior.name.startswith('conf-reader-abba-'), 'dossier ABBA inattendu')
    identity, direct, report_sha = verified_abba(prior)
    if args.local_authorized is None:
        print(json.dumps({'cpu_predecessor_only': True, 'runs': len(bench.ORDER), 'report_sha256': report_sha}))
        return 0
    return run(prior, args.local_authorized.resolve(), identity, direct, report_sha)


if __name__ == '__main__':
    raise SystemExit(main())
