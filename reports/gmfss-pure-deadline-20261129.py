"""Rejeu ABBA de la garde des avances GMFSS seul, profil de test privé existant.

Lancer sous les deux verrous du chantier, lecteur utilisateur fermé et aucun
autre test ou compilation en concurrence. Aucun constructeur, pas de cache
utilisateur. Un seul changement entre A et B : KIRARI_AB_GMFSS_AHEAD_DEADLINE.
"""
from pathlib import Path
import argparse
import importlib.util
import json
import os
import re
import subprocess
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools/bench/zml'))
sys.path.insert(0, str(ROOT / 'tools/bench'))
from lecture import player_environment, run
from nvidia_prebuilt_reuse import cache_identity

spec = importlib.util.spec_from_file_location('combine', ROOT / 'build/chantier-nvidia/lecture-combinee.py')
combine = importlib.util.module_from_spec(spec)
spec.loader.exec_module(combine)
REFERENCE = ROOT / 'build/chantier-nvidia/64af-gmfss-hdr-20261129/manifest.json'


def write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kirari', required=True, type=Path)
    p.add_argument('--profile', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--hdr', action='store_true')
    p.add_argument('--smoke', action='store_true', help='une validation fonctionnelle sans mesure ABBA')
    p.add_argument('--seconds', type=float, default=20)
    a = p.parse_args()
    a.out.mkdir(parents=True)
    env = player_environment(a.profile.resolve())
    cache = Path(env['XDG_CACHE_HOME']) / 'kirari/engines'
    before = cache_identity(cache)
    assert before, 'profil de test vide'
    ref = json.loads(REFERENCE.read_text())
    fixed = [x for x in ref['argv'][1:] if not x.startswith(('--data-dir=', '--stats=', '--bench-out=', '--seconds='))]
    if not a.hdr:
        fixed.append('--sdr')
    write(a.out / 'cache-before.json', before)
    rows = []
    trials = [('warm', False, False)] if a.smoke else [
        ('warm', False, False), ('A1', False, True), ('B1', True, True), ('B2', True, True), ('A2', False, True)]
    for tag, enabled, measured in trials:
        case = a.out / tag
        case.mkdir()
        settings = case / 'settings'
        combine.configure(settings, 'tensorrt', grade=a.hdr)
        params = [str(a.kirari.resolve()), *fixed, f'--seconds={a.seconds}', f'--data-dir={settings}',
                  f'--stats={case / "lecture.tsv"}', f'--bench-out={case / "lecture.toml"}']
        run_env = {**env, 'KIRARI_AB_GMFSS_AHEAD_DEADLINE': str(int(enabled))}
        telemetry = ['nvidia-smi', '--query-gpu=temperature.gpu,clocks.sm,power.draw,memory.used', '--format=csv,noheader']
        write(case / 'manifest.json', {'argv': params, 'deadline': enabled, 'grade': a.hdr, 'measured': measured,
                                       'telemetry_before': subprocess.check_output(telemetry, text=True).strip()})
        run(params, case / 'lecture.log', 240, run_env)
        log = (case / 'lecture.log').read_text(errors='replace')
        assert 'constructeur désactivé' in log and 'construction de aji-v3-' not in log
        assert 'GMFSS union : à chaque instant' in log and 'RIFE à la place' not in log
        if 'passes de RIFE entre clés' in log:
            assert '0 passes de RIFE entre clés' in log
        else:
            assert re.search(r'GMFSS union : \d+ paires, \d+ fusions, \d+ paires en avance', log)
        pattern = r'GMFSS seul : (\d+) avances reprises sans instant à temps, (\d+) avances évitées'
        counts = re.findall(pattern, log)
        assert len(counts) == 1, counts
        result = tomllib.loads((case / 'lecture.toml').read_text())
        grade_passes = [int(x) for x in re.findall(r'profil GPU · grade HDR · [^\n]+?\((\d+) passes\)', log)]
        assert bool(any(grade_passes)) == a.hdr, 'état réel du grade différent du réglage'
        result['ahead_wasted'], result['ahead_avoided'] = map(int, counts[0])
        result['deadline'] = enabled
        result['grade'] = a.hdr
        result['measured'] = measured
        result['telemetry_after'] = subprocess.check_output(telemetry, text=True).strip()
        result['presentation'] = combine.presentation(case / 'lecture')
        assert result['work_height'] == 1080 and result['engine'].lower() == 'tensorrt'
        assert result['presentation']['feedback'] > 0
        assert cache_identity(cache) == before, 'octets des moteurs modifiés'
        write(case / 'result.json', result)
        rows.append({'tag': tag, **result})
        print(tag, result['new_frames'], result['missing'], result['ahead_wasted'], result['ahead_avoided'], flush=True)
    write(a.out / 'results.json', rows)


if __name__ == '__main__':
    main()
