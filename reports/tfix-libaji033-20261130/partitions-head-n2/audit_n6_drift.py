"""Vérifie le témoin historique de la tête, sans minimum ni nouvelle inférence."""

import argparse
import hashlib
import json
from pathlib import Path


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def audit(current, history):
    now = json.loads(current.read_text())
    prev = json.loads(history.read_text())
    runtime_match = all((p.parent / 'runtime.json').is_file() for p in (current, history)) and (
        json.loads((current.parent / 'runtime.json').read_text()) ==
        json.loads((history.parent / 'runtime.json').read_text()))
    old = {r['case']: r for r in prev['parity'] if 'conf' in
           Path(r['modes']['serial']['directory']).relative_to(history.parent).parts}
    if len(old) != 3 or len(now['parity']) != 3 or now['batch'] != 2 or now['role'] != 'conf':
        raise ValueError('preuves N2/N3 hors périmètre')
    base_now, base_old = now['plans']['6'], prev['plans']['conf']['6']
    for plan in (base_now, base_old, now['plans']['2']):
        if sha(Path(plan['plan'])) != plan['sha']:
            raise ValueError('moteur archivé modifié')
    rows = []
    for row in now['parity']:
        previous = old[row['case']]
        if any(previous[k] != row[k] for k in ('input_sha', 'oracle_sha')) or not previous['eligible']:
            raise ValueError('témoin historique incompatible ou écarté')
        outputs = {}
        for lane in ('serial', 'parallel'):
            a, b = row['modes'][lane], previous['modes'][lane]
            for evidence in (a, b):
                for label in ('baseline', 'partition'):
                    p = Path(evidence['directory']) / f'{label}.f16'
                    if p.stat().st_size != 2 * 777600 or sha(p) != evidence[f'{label}_sha']:
                        raise ValueError(f'sortie brute modifiée : {p}')
            outputs[lane] = {'n2_matches_archived_n6': a['partition_sha'] == b['baseline_sha'],
                             'fresh_n6_matches_archived': a['baseline_sha'] == b['baseline_sha'],
                             'fresh_n6_eligible': a['baseline_eligible'],
                             'n2_changed_words_vs_fresh_n6': a['candidate_vs_baseline_words']['changed_words']}
        rows.append({'case': row['case'], 'modes': outputs})
    return {'same_runtime_manifest': runtime_match, 'fresh_n6_same_plan': base_now['sha'] == base_old['sha'],
            'same_n6_bindings': base_now['loaded_inspector']['bindings'] == base_old['loaded_inspector']['bindings'],
            'same_n6_inspector': base_now['loaded_inspector']['inspector_sha'] == base_old['loaded_inspector']['inspector_sha'],
            'fresh_quality_green_unchanged': now['quality_green'], 'cases': rows}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('current', type=Path)
    parser.add_argument('history', type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.current.resolve(), args.history.resolve()), indent=2))
