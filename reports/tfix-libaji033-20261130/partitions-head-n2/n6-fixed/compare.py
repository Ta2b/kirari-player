"""Rejoue les plans tête N6 historique et N2 archivés; aucun constructeur."""
import argparse
import csv
from pathlib import Path
import runpy
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import head_n2 as head  # noqa: E402

d = head.d
N2 = d.CAMPAIGN / 'tfix-partitions-head-n2-quality-20261130' / 'decision.json'
N2_SHA = '1e32830d09e4a61d4ea462406fa3958db3341978110a399928473d07d6615920'
RUNTIME_SHA = 'a2097cd9f608471bdd4bcf38af57baf962ce178eaad7b5d3e420e387599d854f'
PLAN_SHA = {
    6: 'ee788dc186f6b0c265f5c0f13c523a38ed53f765c5f2054d2ed80e0f374b69e5',
    2: 'a0ecae79d60ba037bec5b5aa7e8fb9ff4ed1d8f68ce0b624dd708b6638f2b18f',
}
DRIVER = '620.70.06'
SHAPE = d.ROLES[head.ROLE]['output']


def archive_plan(decision, plan, n, model):
    path = decision.parent / 'plans' / head.ROLE / f'N{n}' / 'final.plan'
    d.require(path.is_file() and not path.is_symlink(), f'Plan archivé absent : {path}')
    d.require(str(path) == plan['plan'] and path.stat().st_size == plan['bytes'] and
              d.sha(path) == plan['sha'] == PLAN_SHA[n] and plan['model'] == model,
              f'Identité du plan archivé différente : {path}')
    for prefix in ('build', 'loaded'):
        proof = d.check_inspector(path.with_name(f'{prefix}.layers.json'), head.ROLE, n)
        d.require(proof == plan[f'{prefix}_inspector'], f'Inspector {prefix} différent : {path}')
    return plan


def gpu_identity(telemetry):
    row, = csv.DictReader(telemetry.splitlines(), skipinitialspace=True)
    d.require((row['uuid'], row['name'], row['driver_version']) ==
              (d.GPU_UUID, 'NVIDIA GeForce RTX 4070 Ti', DRIVER),
              'GPU ou pilote différent du passage historique')


def preflight():
    models, rows, proof = head.preflight(head.CPU)
    history = head.pinned_json(head.N3, head.N3_SHA)
    trial = head.pinned_json(N2, N2_SHA)
    d.require(trial['role'] == head.ROLE and trial['batch'] == head.BATCH
              and trial['proof'] == proof and not trial['timing'], 'Archive N2 hors périmètre')
    plans = {6: archive_plan(head.N3, history['plans'][head.ROLE]['6'], 6, models['original']),
             2: archive_plan(N2, trial['plans']['2'], 2, models['2'])}
    runtime = head.pinned_json(head.N3.with_name('runtime.json'), RUNTIME_SHA)
    d.require(head.pinned_json(N2.with_name('runtime.json'), RUNTIME_SHA) == runtime,
              'Runtime N2 différent du témoin')
    for decision in (head.N3, N2):
        gpu_identity(decision.with_name('gpu-before.csv').read_text())
    old = [row for row in history['parity'] if row['role'] == head.ROLE]
    archived = {}
    for row, baseline, candidate in zip(rows, old, trial['parity'], strict=True):
        d.require(all(row[k] == baseline[k] == candidate[k] for k in ('case', 'input_sha', 'oracle_sha')),
                  'Appuis ou oracles différents entre archives')
        archived[row['case']] = {}
        oracle = d.read_raw(row['oracle'], SHAPE, '<f4', row['oracle_sha'])
        for lane in head.MODES:
            a, b = baseline['modes'][lane], candidate['modes'][lane]
            fp16 = d.read_raw(Path(a['directory']) / 'baseline.f16', SHAPE, '<f2', a['baseline_sha'])
            d.read_raw(Path(b['directory']) / 'partition.f16', SHAPE, '<f2', b['partition_sha'])
            d.require(a['baseline_sha'] == b['partition_sha'] and d.gate(head.ROLE, d.quality(head.ROLE, fp16, oracle)),
                      f'Parité brute archivée absente : {row["case"]}/{lane}')
            archived[row['case']][lane] = a['baseline_sha']
    return rows, plans, runtime, archived, {**proof, 'n2_decision_sha': N2_SHA,
                                           'runtime_sha': RUNTIME_SHA, 'bench_sha': d.BENCH_SHA,
                                           'driver': DRIVER}


def live_exact(parity, archived):
    return head.exact_matrix(parity) and all(
        m['baseline_sha'] == m['partition_sha'] == archived[r['case']][lane]
        for r in parity for lane, m in r['modes'].items())


def timing(out, result, row):
    case, = (r for r in result['parity'] if r['case'] == row['case'])
    for lane in head.MODES:
        evidence = case['modes'][lane]
        folder = Path(evidence['directory'])
        for label in ('baseline', 'partition'):
            d.read_raw(folder / f'{label}.f16', SHAPE, '<f2', evidence[f'{label}_sha'])
        for plan in result['plans'].values():
            d.require(d.sha(plan['plan']) == plan['sha'], 'Plan modifié avant chrono')
        d.read_raw(row['input'], d.ROLES[head.ROLE]['input'], '<f2', row['input_sha'])
        plan6, plan2 = (result['plans'][n]['plan'] for n in (6, 2))
        log = d.invoke([d.BENCH, 'bench', lane, plan6, plan2, 2, row['input'], folder],
                       folder, 'timing', out, timeout=45)
        result['timing'].append({'lane': lane, 'memory': d.mem_report(log), **d.summarize_timing(log, lane)})
        d.write(out / 'decision.json', result)


def telemetry(out, stage):
    data = d.telemetry()
    gpu_identity(data)
    (out / f'gpu-{stage}.csv').write_text(data)


def desktop_telemetry(out, label):
    root = Path(__file__).resolve().parents[4]
    gate = root / 'reports/nvidia-stack-upgrade-20261130/gmfss-ifnet-gridnet-split/run.py'
    sample = runpy.run_path(str(gate))['require_graphics_diagnostic']()
    d.write(out / f'desktop-{label}.json', sample)
    return sample


def run(out, *, quality_only=False, desktop=False):
    d.require(out.parent == d.CAMPAIGN and not out.exists(), 'Dossier GPU neuf sous chantier-nvidia requis')
    d.assert_lock()
    d.guard(out.parent)
    rows, plans, runtime, archived, proof = preflight()
    d.require(d.verify_runtime() == runtime, 'Runtime effectif distinct des archives')
    out.mkdir(mode=0o700)
    d.write(out / 'runtime.json', runtime)
    result = {'scope': 'Tête isolée 540x960 source, GPU Ada; allocations séparées, hors colle/B2/lecteur',
              'proof': proof, 'plans': plans, 'archived_words_sha': archived, 'parity': [], 'timing': [],
              'quality_green': False, 'quality_only': quality_only, 'desktop_diagnostic': desktop,
              'complete': False}
    try:
        telemetry(out, 'before')
        for row in rows:
            result['parity'].append(d.parity_case(out, head.ROLE, head.BATCH, plans, row))
            d.write(out / 'decision.json', result)
        d.require(live_exact(result['parity'], archived), 'Parité non exacte contre N6 archivé; chronos interdits')
        result['quality_green'] = True
        d.write(out / 'decision.json', result)
        if quality_only:
            telemetry(out, 'after-quality')
            d.require(d.verify_runtime() == runtime, 'Runtime différent après la parité')
            return
        d.require(rows[-1]['case'] == 'real-013', 'Mire chrono différente')
        telemetry(out, 'before-timing')
        if desktop:
            result['desktop_before'] = desktop_telemetry(out, 'before-timing')
        timing(out, result, rows[-1])
        telemetry(out, 'after')
        if desktop:
            result['desktop_after'] = desktop_telemetry(out, 'after')
        d.require(d.verify_runtime() == runtime, 'Runtime différent après le banc')
        winners = [r['lane'] for r in result['timing'] if r['eligible']]
        result['local_timing_winners'] = [] if desktop else winners
        if desktop:
            result['desktop_timing_candidates'] = winners
        result['complete'] = True
    except Exception as error:
        result['error'] = repr(error)
        raise
    finally:
        d.write(out / 'decision.json', result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    sub.add_parser('dry-run')
    gpu = sub.add_parser('compare')
    gpu.add_argument('--local-authorized', required=True, action='store_true')
    gpu.add_argument('--quality-only', action='store_true', help='aucun chrono, aucune décision de performance')
    gpu.add_argument('--desktop-diagnostic', action='store_true', help='chronos indicatifs sous bureau actif, aucune promotion')
    gpu.add_argument('out', type=Path)
    args = parser.parse_args()
    if args.action == 'dry-run':
        rows, plans, runtime, archived, _ = preflight()
        d.require(d.verify_runtime() == runtime, 'Runtime effectif distinct des archives')
        for n, plan in plans.items():
            print(f'N{n} : {plan["sha"]}; Inspector chargé {plan["loaded_inspector"]["inspector_sha"]}')
        print(f'{len(rows)} cas × {len(head.MODES)} voies : entrées/oracles et {sum(map(len, archived.values()))} '
              'paires brutes N6/N2 exactes authentifiées. Aucun GPU ni construction.')
    else:
        d.require(not args.desktop_diagnostic or not args.quality_only and 'desktop' in args.out.name,
                  'diagnostic bureau : dossier distinct et chrono explicite requis')
        run(args.out.resolve(), quality_only=args.quality_only, desktop=args.desktop_diagnostic)


if __name__ == '__main__':
    main()
