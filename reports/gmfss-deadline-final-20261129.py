"""Qualification fonctionnelle du garde-fou fixé, sans variable de banc.

Exécuter sous les deux verrous GPU, sur profil privé existant. Aucun constructeur.
Les mesures de performance comparatives sont celles des ABBA séparés.
"""
from pathlib import Path
import csv
import importlib.util
import json
import os
import re
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools/bench/zml'))
sys.path.insert(0, str(ROOT / 'tools/bench'))
from lecture import player_environment, run, presentation
from nvidia_prebuilt_reuse import cache_identity

spec = importlib.util.spec_from_file_location('seek', ROOT / 'build/chantier-nvidia/qualifier-seek-combine.py')
seek = importlib.util.module_from_spec(spec)
spec.loader.exec_module(seek)
reference = json.loads((ROOT / 'build/chantier-nvidia/64af-gmfss-hdr-20261129/manifest.json').read_text())
fixed = [x for x in reference['argv'][1:] if not x.startswith(('--data-dir=', '--stats=', '--bench-out=', '--seconds='))]
binary, profile, out = map(lambda x: Path(x).resolve(), sys.argv[1:])
out.mkdir(parents=True)
env = player_environment(profile)
env.pop('KIRARI_AB_GMFSS_AHEAD_DEADLINE', None)
cache = Path(env['XDG_CACHE_HOME']) / 'kirari/engines'
before = cache_identity(cache)
assert before

for tag, seconds, hdr in [('fixed', 20, False), ('hdr', 20, True), ('seek', 12, False), ('instant', 6, False)]:
    case = out / tag
    case.mkdir()
    settings = case / 'settings'
    seek.combine.configure(settings, 'tensorrt', grade=hdr)
    args = list(fixed)
    if not hdr:
        args.append('--sdr')
    if tag == 'instant':
        args = [x for x in args if not x.startswith('--rife=')]
        play = settings / 'play.toml'
        play.write_text(play.read_text().replace('factor = 0', 'rife = 2').replace('auto = false', 'auto = true\nauto_mode = "libre"'))
    if tag == 'seek':
        args.append('--keys=3:Right,7:Left')
    argv = [str(binary), *args, f'--seconds={seconds}', f'--data-dir={settings}',
            f'--stats={case / "lecture.tsv"}', f'--bench-out={case / "lecture.toml"}']
    (case / 'command.json').write_text(json.dumps(argv, ensure_ascii=False, indent=2)+'\n')
    run(argv, case / 'lecture.log', 240, env)
    log = (case / 'lecture.log').read_text(errors='replace')
    result = tomllib.loads((case / 'lecture.toml').read_text())
    assert 'constructeur désactivé' in log and 'construction de aji-v3-' not in log
    assert 'GMFSS union : à chaque instant' in log and 'RIFE à la place' not in log and 'RIFE mouvement :' not in log
    assert result['engine'].lower() == 'tensorrt' and result['work_height'] == 1080
    assert any(x['name'] == 'rôle interpolation' and x['count'] > 0 for x in result['gpu_stage'])
    grade_passes = [int(x) for x in re.findall(r'profil GPU · grade HDR · [^\n]+?\((\d+) passes\)', log)]
    assert bool(any(grade_passes)) == hdr
    counts = re.findall(r'GMFSS seul : (\d+) avances reprises sans instant à temps, (\d+) avances évitées', log)
    assert counts
    result['ahead_wasted'] = sum(int(a) for a, b in counts)
    result['ahead_avoided'] = sum(int(b) for a, b in counts)
    result['presentation'] = presentation(case / 'lecture')
    assert result['presentation']['feedback'] > 0
    if tag in ('fixed', 'hdr'):
        assert result['ahead_avoided'] > 0, 'garde fixe non observée'
    if tag == 'seek':
        with (case / 'lecture.tsv').open(newline='', encoding='utf-8') as stream:
            result['seek'] = seek.analyse_rows(list(csv.DictReader(stream, delimiter='\t')))
        assert result['seek']['valid'], result['seek']
        assert re.findall(r'--keys : (Right|Left)\s*$', log, re.MULTILINE) == ['Right', 'Left']
    if tag == 'instant':
        assert 'mode Rapide :' in log and 'mode Rapide inactif' not in log
        assert result['ahead_avoided'] == 0, 'garde fixe appliquée en Instantané'
    assert before == cache_identity(cache)
    (case / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print(tag, result['new_frames'], result['presentation']['feedback'], result['ahead_avoided'], flush=True)
