"""Functional validation of the final four-model reader; no benchmark claims.

Each case uses a pre-existing private cache and a new configuration. The two
retired settings are deliberately read from TOML, not overridden by CLI.
Run under the shared GPU locks, with no user player and no constructor.
"""
from pathlib import Path
import importlib.util
import json
import re
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools/bench/zml'))
sys.path.insert(0, str(ROOT / 'tools/bench'))
from lecture import player_environment, run, presentation
from nvidia_prebuilt_reuse import cache_identity

spec = importlib.util.spec_from_file_location('combine', ROOT / 'build/chantier-nvidia/lecture-combinee.py')
combine = importlib.util.module_from_spec(spec)
spec.loader.exec_module(combine)

reference = json.loads((ROOT / 'build/chantier-nvidia/64af-gmfss-hdr-20261129/manifest.json').read_text())
args = [x for x in reference['argv'][1:] if not x.startswith(('--data-dir=', '--stats=', '--bench-out=',
        '--seconds=', '--motion=', '--rife-model='))]
binary, output = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
output.mkdir(parents=True)
cases = {
    'rife422': (Path('/tmp/kirari-64af-rife422-long165-A-20261129'),
                'engine = "rife"\nmodel = "rife_v4.22_lite.onnx"', 'rife_v4.22_lite'),
    'rife425-legacy': (Path('/tmp/kirari-rife-verdict-v3-rife425-seed-20261129'),
                       'engine = "rife"\nmodel = "rife_v4.22_lite.onnx"\ngmfss_middle = true', 'rife_v4.25'),
    'distildrba': (ROOT / 'build/chantier-nvidia/lot2-drba-reprise-20261128',
                   'engine = "distil_drba"', 'DistilDRBA'),
    'gmfss-legacy': (Path('/tmp/kirari-gmfss-conv-cache-final-20261129'),
                    'engine = "gmfss_union"\ngmfss_every_instant = false', 'GMFSS'),
}
for tag, (profile, legacy, expected) in cases.items():
    case = output / tag
    case.mkdir()
    settings = case / 'settings'
    combine.configure(settings, 'tensorrt', grade=False)
    play = settings / 'play.toml'
    play.write_text(play.read_text().replace('[interpolation]\n', f'[interpolation]\n{legacy}\n'))
    env = player_environment(profile)
    cache = Path(env['XDG_CACHE_HOME']) / 'kirari/engines'
    before = cache_identity(cache)
    assert before, f'cache vide {tag}'
    argv = [str(binary), *args, '--seconds=3', '--sdr', f'--data-dir={settings}',
            f'--stats={case / "lecture.tsv"}', f'--bench-out={case / "lecture.toml"}']
    (case / 'command.json').write_text(json.dumps(argv, ensure_ascii=False, indent=2)+'\n')
    run(argv, case / 'lecture.log', 240, env)
    log = (case / 'lecture.log').read_text(errors='replace')
    result = tomllib.loads((case / 'lecture.toml').read_text())
    assert 'constructeur désactivé' in log and 'construction de aji-v3-' not in log
    assert 'RIFE à la place' not in log and 'lecture sans elle' not in log
    assert 'profil GPU · grade HDR' not in log
    assert result['engine'].lower() == 'tensorrt' and result['work_height'] == 1080
    assert any(x['name'] == 'rôle interpolation' and x['count'] > 0 for x in result['gpu_stage'])
    if tag.startswith('rife'):
        assert result['rife_model'].startswith(expected) and 'GMFSS union : à chaque instant' not in log
        assert 'RIFE mouvement :' in log
    elif tag == 'distildrba':
        assert 'DistilDRBA ×2' in log
    else:
        assert 'GMFSS union : à chaque instant' in log and 'RIFE mouvement :' not in log
        assert re.search(r'GMFSS union : \d+ paires, \d+ fusions, \d+ paires en avance', log)
    result['presentation'] = presentation(case / 'lecture')
    assert result['presentation']['feedback'] > 0
    assert before == cache_identity(cache), f'cache modifié {tag}'
    (case / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print(tag, result['new_frames'], result['presentation']['feedback'], flush=True)
