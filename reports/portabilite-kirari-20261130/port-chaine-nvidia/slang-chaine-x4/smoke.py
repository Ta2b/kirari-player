#!/usr/bin/env python3
"""Prépare puis vérifie la chaîne Slang dans le vrai lecteur ×4/HDR."""

import argparse
import fcntl
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'span/mlir-parity/player'))
import run_pair as pair  # noqa: E402

fixed = pair.fixed
need = pair.need
sha = pair.sha
ORDERS = {'smoke': ('slang',), 'pair': ('control', 'slang'),
          'abba': ('control', 'slang', 'slang', 'control')}


def prepare(work, receipt, order, profile_dispatches=False):
    manifest = pair.load(receipt)
    prepared, source, base, src_profile = fixed.motion.preflight()
    control, module = Path(base['module']), Path(manifest['module'])
    artifact = sha(pair.ARTIFACT)
    need(manifest['name'] == 'slang' and manifest['span_artifact_sha256'] == artifact and
         sha(control) == manifest['control_module_sha256'] == base['module_sha256'] and
         sha(module) == manifest['module_sha256'] and pair.read_abi(control) == pair.read_abi(module),
         'module Slang ou témoin différent')
    work.mkdir(parents=True, exist_ok=False)
    arms = {name: pair.arm_for(name, work / name, prepared, source, base, src_profile,
                               control if name == 'control' else module, artifact) for name in dict.fromkeys(ORDERS[order])}
    source_evidence, grid = fixed.source_grid(source['argv'][2])
    cells = []
    for index, name in enumerate(ORDERS[order], 1):
        arm = arms[name]
        folder = work / f'{index}-{name}'
        folder.mkdir()
        rec = {**arm['base_settings'], **{k: arm[k] for k in ('profile', 'app', 'module', 'module_sha256')}}
        record, config, argv, env = fixed.prepare_cell(prepared, pair.MODE, rec, folder, source['argv'][2], 'motion')
        if profile_dispatches:
            argv.append('--profile-dispatches')
        for flag, model in (('--model=', 'span'), ('--rife-model=', 'rife')):
            weight, = [word.removeprefix(flag) for word in argv if word.startswith(flag)]
            need(sha(Path(weight)) == prepared[model]['sha256'], f'poids de la commande différents : {model}')
        need(env.get(pair.MOTION_ENV) == '1' and '--rife=4' in argv and '--rife-image' not in argv,
             'recette fixe B2 mouvement absente')
        cell = dict(arm=name, folder=str(folder), argv=argv, env={k: env[k] for k in pair.ENV_KEYS if k in env},
                    config=config, settings=record['settings'], settings_sha256=sha(folder / 'play-requested.toml'),
                    app_sha256=arm['app_sha256'], module=arm['module'], module_sha256=arm['module_sha256'],
                    source_sha256=source['source_sha256'], span_plan_sha256=artifact)
        fixed.common.dump(folder / 'command.json', cell)
        cells.append(cell)
    fixed.common.dump(work / 'prepared.json', dict(arms=arms, receipt=str(receipt), receipt_sha256=sha(receipt),
        span_key=base['expected_new_span_key'], cells=cells, source=source_evidence, grid=grid,
        profile_dispatches=profile_dispatches, gpu_accessed=False))
    print(json.dumps(dict(cpu_preflight=True, workspace=str(work), pts=len(grid), order=ORDERS[order])))


def run(work):
    staged = pair.load(work / 'prepared.json')
    receipt = Path(staged['receipt'])
    first = staged['cells'][0]
    need(not (work / 'summary.json').exists() and sha(receipt) == staged['receipt_sha256'] and
         first['source_sha256'] == sha(Path(first['argv'][2])), 'lecture préparée différente')
    manifest = pair.load(receipt)
    locks = (Path('/run/user/1000/kirari-banc-zml-1000.lock'), fixed.p.ROOT / 'build/chantier-nvidia/rtx.lock')
    grid = {int(pts): phase for pts, phase in staged['grid'].items()}
    rows = []
    with locks[0].open('rb') as primary, locks[1].open('rb') as secondary:
        for lock in (primary, secondary):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for cell in staged['cells']:
            name = cell['arm']
            result = pair.cell_run(cell, staged['arms'][name], staged['span_key'], grid)
            log_path = Path(cell['folder']) / 'reader.log'
            log = log_path.read_text() if log_path.is_file() else ''
            marker = manifest['marker'] + ' '
            loaded = sorted({line.split(marker, 1)[1].strip() for line in log.splitlines() if marker in line})
            expected = manifest['expected_loaded_files'] if name == 'slang' else []
            closure = loaded == expected and manifest['refusal_marker'] not in log
            result.update(slang_loaded_files=loaded, slang_expected_files=expected,
                          slang_full_closure=closure, completed=bool(result['completed'] and closure))
            rows.append(result)
            if not result['completed']:
                break
    complete = len(rows) == len(staged['cells']) and all(r['completed'] for r in rows)
    views = [r['presentation'] for r in rows if 'presentation' in r]
    paired = len(views) == len(staged['cells']) and all(max(v[key] for v in views) - min(v[key] for v in views) <= 42_000
                                                        for key in ('first_pts_us', 'last_pts_us'))
    fixed.common.dump(work / 'summary.json', dict(completed=complete, same_window=paired, rows=rows))
    print(json.dumps(dict(completed=complete, same_window=paired, summary=str(work / 'summary.json'))))
    return 0 if complete and paired else 3


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('prepare', 'run'))
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--receipt', type=Path)
    parser.add_argument('--order', choices=ORDERS, default='smoke')
    parser.add_argument('--profile-dispatches', action='store_true')
    args = parser.parse_args()
    if args.mode == 'prepare':
        need(args.receipt is not None, 'reçu de construction requis')
        prepare(args.work.resolve(), args.receipt.resolve(), args.order, args.profile_dispatches)
    else:
        raise SystemExit(run(args.work.resolve()))
