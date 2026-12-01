"""Banc cache de formes GMFSS, avec plans immuables et profils privés."""
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
import tomllib

root = Path('/home/ta2b/Documents/Ultimate-Anime-VideoPlayer')
sys.path.insert(0, str(root / 'tools/bench'))
from nvidia_prebuilt_e2e import essai_exclusif, first_frame, player_environment, player_run, write_json
from nvidia_prebuilt_reuse import cache_identity, IMPORTED

base = Path('/tmp/kirari-gmfss-mix-cache-20261129')
work = Path(sys.argv[3]) if len(sys.argv) > 3 else Path('/tmp/kirari-gmfss-conv-cache-20261129')
mode, bindir = sys.argv[1], Path(sys.argv[2])
assert mode in ('red', 'cold', 'warm', 'warm-repeat', 'baseline-repeat', 'bad', 'warm-after-bad',
                'stale', 'warm-after-stale')
if not work.exists():
    work.mkdir()
    def copy_immutable(source, dest):
        if Path(source).suffix in ('.onnx', '.span8', '.engine'):
            os.link(source, dest)
            return dest
        return shutil.copy2(source, dest)
    shutil.copytree(base / 'profil/.cache/kirari', work / 'profil/.cache/kirari', copy_function=copy_immutable)
    shutil.copytree(base / 'reglages', work / 'reglages')
case = work / mode
case.mkdir()
if mode == 'baseline-repeat':
    # L'archive de preuve contient les quatre binaires, pas les modèles du lecteur.
    exact = case / 'bin'
    exact.mkdir()
    for name in ('kirari', 'kirari_backend_tensorrt.so', 'kirari_backend_vulkan.so', 'trtexec'):
        shutil.copy2(bindir / name, exact / name)
    (exact / 'models').symlink_to((root / 'build/lecteur-zml/src/app/models').resolve(strict=True),
                                  target_is_directory=True)
    bindir = exact
cache = work / 'profil/.cache/kirari/engines'
before = cache_identity(cache)
forms_before = {p.name: p.read_text() for p in cache.glob('gmfss-mix-*.formes')}
if mode in ('bad', 'stale'):
    assert len(forms_before) == 2
    for name in forms_before:
        (case / name).write_text(forms_before[name])
        if mode == 'bad':
            (cache / name).write_text('kirari-gmfss-conv 1\nshape courte\n')
        else:
            lines = forms_before[name].splitlines()
            row = lines[1].split(' ')
            row[6] = '4096'  # syntaxe valide, forme absente de l'espace réel de cette couche
            lines[1] = ' '.join(row)
            (cache / name).write_text('\n'.join(lines) + '\n')
env = player_environment(work)
env.pop('LD_LIBRARY_PATH', None)
env.pop('LD_PRELOAD', None)
env.pop('KIRARI_AB_GMFSS_PACKED_SPLATS', None)
cmd = json.loads((base / 'warm-gpu/command.json').read_text())
cmd[0] = str(bindir / 'kirari')
stats, log, bench = (case / f'lecture.{suffix}' for suffix in ('tsv', 'log', 'toml'))
for prefix, value in (('--data-dir=', work / 'reglages'), ('--stats=', stats), ('--bench-out=', bench), ('--seconds=', 3)):
    cmd = [prefix + str(value) if arg.startswith(prefix) else arg for arg in cmd]
assert '--trt-cache-only' in cmd
write_json(case / 'command.json', cmd)
with essai_exclusif():
    t0 = time.monotonic_ns() // 1000
    player_run(cmd, log, 240, env)
    t1 = time.monotonic_ns() // 1000
text = log.read_text(errors='replace')
result = first_frame(stats, t0, t1)
assert not IMPORTED.search(text) and 'construction de aji-v3-' not in text
assert cache_identity(cache) == before and result['first_visible_ms'] is not None
assert 'GMFSS union : à chaque instant' in text and 'GMFSS union natif indisponible' not in text
with bench.open('rb') as f:
    data = tomllib.load(f)
assert any('GMFSS' in s['name'] and s['count'] for s in data['gpu_stage'])
forms_after = {p.name: p.read_text() for p in cache.glob('gmfss-mix-*.formes')}
reused = [int(n) for n in re.findall(r'(\d+) formes reprises du cache', text)]
result.update(forms=sorted(forms_after), reused=reused)
write_json(case / 'result.json', result)
print(json.dumps(result), flush=True)
assert len(forms_after) == 2 and all(v.startswith('kirari-gmfss-conv 1\n') for v in forms_after.values()), 'les deux caches de formes validées manquent'
if mode in ('warm', 'warm-repeat', 'warm-after-bad', 'warm-after-stale'):
    assert len(reused) == 2 and all(n > 0 for n in reused)
    assert forms_before == forms_after
elif mode in ('red', 'cold', 'bad'):
    assert not any(reused)
elif mode == 'baseline-repeat':
    assert not reused and forms_before == forms_after
elif mode == 'stale':
    assert len(reused) == 2 and all(n > 0 for n in reused)
    assert all(' 4096 ' not in v for v in forms_after.values())
