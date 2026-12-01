"""TemporalFix S1 : contrôle CPU, puis parité N2 tête seule sous verrou ; aucun chrono."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import partition_driver as d  # noqa: E402

CPU = d.CAMPAIGN / 'tfix-partitions-cpu-20261130'
N3 = d.CAMPAIGN / 'tfix-partitions-gpu-N3-quality-20261130' / 'decision.json'
CPU_SHA = 'fa03feb16532b61c3b14c95fa949f4904f8d31918898278783b0f3ebcde3cf7c'
N3_SHA = '5b3bde00dda36073ee9be4494ab0a270b397c5fb92a46f078537352af10f6b80'
CASES = ('synth-0', 'real-002', 'real-013')
ROLE, BATCH = 'conf', 2
MODES = ('serial', 'parallel')


def pinned_json(path, expected):
    d.require(d.sha(path) == expected, f'Empreinte de preuve différente : {path}')
    return d.read_json(path)


def exact_matrix(rows):
    if tuple(row.get('case') for row in rows) != CASES:
        return False
    for row in rows:
        if row.get('eligible') is not True or row.get('series_parallel_bit_exact') != {
            'baseline': True, 'partition': True
        } or set(row.get('modes', {})) != set(MODES):
            return False
        for lane in row['modes'].values():
            words = lane.get('candidate_vs_baseline_words') or {}
            if (lane.get('eligible') is not True or words.get('bit_identical') is not True
                    or words.get('changed_words') != 0 or words.get('count') != 777600):
                return False
    return True


def preflight(cpu):
    d.require(cpu == CPU, 'Dossier CPU historique épinglé requis')
    proof = pinned_json(cpu / 'manifest.json', CPU_SHA)
    n3 = pinned_json(N3, N3_SHA)
    models, rows = proof['models'][ROLE], proof['cases'][ROLE]
    old = [row for row in n3['parity'] if row['role'] == ROLE]
    d.require(n3['cpu_manifest_sha'] == CPU_SHA and n3['batches'] == [3] and not n3['timing'] and
              exact_matrix(old) and all(row['batch'] == 3 for row in old), 'Témoin N3 tête seule absent ou rouge')
    d.require(n3['plans'][ROLE]['6']['model'] == models['original'], 'Témoin N6 différent')
    d.require(proof['cpu_gate'] is True and proof['providers'] == ['CPUExecutionProvider'] and
              proof['minimum_psnr'] == d.MIN_PSNR and tuple(row['case'] for row in rows) == CASES,
              'Preuve CPU de référence incomplète')
    d.require(d.sha(d.PARTS / 'proof.json') == proof['derived_sha'], 'Dérivation ONNX différente')
    for key in ('original', '2'):
        model = models[key]
        d.require(d.sha(model['path']) == model['sha256'], f'ONNX tête {key} différent')
    spec = d.ROLES[ROLE]
    d.require(tuple(models['2']['output']) == (BATCH, *spec['output'][1:]), 'Sortie N2 différente')
    for row, historically in zip(rows, old, strict=True):
        d.require(row['cpu_gate'] is True and row['cpu_partitions']['2']['absolute_gate'] is True and
                  row['input_sha'] == historically['input_sha'] and
                  row['oracle_sha'] == historically['oracle_sha'] == d.EXPECTED_ORACLE[ROLE][row['case']],
                  f'Appuis/ou oracle différents : {row["case"]}')
        d.read_raw(row['input'], spec['input'], '<f2', row['input_sha'])
        d.read_raw(row['oracle'], spec['output'], '<f4', row['oracle_sha'])
        if 'archived_gpu' in row:
            d.read_raw(row['archived_gpu'], spec['output'], '<f2', row['archived_gpu_sha'])
        if 'capture' in row:
            d.require(d.sha(row['capture']) == row['capture_sha'], 'Capture réelle différente')
    aligned = d.alignment(ROLE, BATCH)
    d.require(all(row['all_direct_256_aligned'] for row in aligned.values()), 'Décalages N2 non alignés')
    return models, rows, {'cpu_manifest_sha': CPU_SHA, 'n3_decision_sha': N3_SHA,
                          'models': {key: models[key]['sha256'] for key in ('original', '2')},
                          'alignment': aligned}


def replay_cpu(models, rows):
    import onnxruntime as ort

    ort.disable_telemetry_events()
    spec = d.ROLES[ROLE]
    active = d.cpu_session(models['original']['path'], True)
    baseline = d.cpu_session(models['original']['path'], False)
    candidate = d.cpu_session(models['2']['path'], False)
    for row in rows:
        source = d.read_raw(row['input'], spec['input'], '<f2', row['input_sha']).astype('<f4')
        oracle = d.read_raw(row['oracle'], spec['output'], '<f4', row['oracle_sha'])
        active_words = d.compare_words(d.run_cpu(active, ROLE, source, 6), oracle)
        plain = d.run_cpu(baseline, ROLE, source, 6)
        split = d.np.concatenate([d.run_cpu(candidate, ROLE, source[i:i+BATCH], BATCH)
                                  for i in range(0, 6, BATCH)])
        split_words = d.compare_words(split, plain)
        d.require(active_words['bit_identical'] and split_words['bit_identical'] and
                  d.gate(ROLE, d.quality(ROLE, split, oracle)), f'Rejeu ORT FP32 différent : {row["case"]}')
        print(f'{row["case"]} : oracle FP32 reproduit, N6/N2 sans optimisation exacts '
              f'({split_words["count"]} mots).')


def run(cpu, out):
    d.require(out.parent == d.CAMPAIGN and not out.exists(), 'Dossier GPU neuf sous chantier-nvidia requis')
    d.assert_lock()
    models, rows, proof = preflight(cpu)
    d.guard(out.parent)
    runtime = d.verify_runtime()
    out.mkdir(mode=0o700)
    d.write(out / 'runtime.json', runtime)
    result = {'role': ROLE, 'batch': BATCH, 'proof': proof, 'plans': {}, 'parity': [],
              'quality_green': False, 'timing': [], 'scope': 'Parité tête isolée ; B2 et colle non exécutés'}
    try:
        (out / 'gpu-before.csv').write_text(d.telemetry())
        for n, key in ((6, 'original'), (BATCH, '2')):
            result['plans'][n] = d.build_plan(out, ROLE, n, models[key])
        for row in rows:
            result['parity'].append(d.parity_case(out, ROLE, BATCH, result['plans'], row))
            d.write(out / 'decision.json', result)
        d.require(exact_matrix(result['parity']), 'Parité N2 tête incomplète, rouge ou non exacte')
        (out / 'gpu-after.csv').write_text(d.telemetry())
        d.require(d.verify_runtime() == runtime, 'Runtime différent après parité')
        result['quality_green'] = True
    except Exception as error:
        result['error'] = repr(error)
        raise
    finally:
        d.write(out / 'decision.json', result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    sub.add_parser('verify-cpu')
    gpu = sub.add_parser('quality-only')
    gpu.add_argument('out', type=Path)
    gpu.add_argument('--local-authorized', action='store_true', required=True)
    args = parser.parse_args()
    if args.action == 'verify-cpu':
        models, rows, _ = preflight(CPU)
        replay_cpu(models, rows)
        print(f'Preuves CPU vérifiées : {len(rows)} cas, N6/N2 tête, aucun GPU.')
    else:
        run(CPU, args.out.resolve())


if __name__ == '__main__':
    main()
