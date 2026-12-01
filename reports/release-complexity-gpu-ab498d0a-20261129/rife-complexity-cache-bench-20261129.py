"""Vérifie le verdict RIFE de la remise en forme, sans construction ni cache utilisateur."""
import json
import os
from pathlib import Path
import shutil
import sys
import time
import tomllib

ROOT = Path('/home/ta2b/Documents/Ultimate-Anime-VideoPlayer')
sys.path.insert(0, str(ROOT / 'tools/bench'))
from nvidia_prebuilt_e2e import essai_exclusif, first_frame, player_environment, player_run, write_json
from nvidia_prebuilt_reuse import cache_identity, IMPORTED

base = Path('/tmp/kirari-64af-rife422-long165-A-20261129')
work = Path('/tmp/kirari-complexity-rife-cache-20261129')
mode, source_bin = sys.argv[1], Path(sys.argv[2])
assert mode in ('cold', 'warm', 'tfix')
if mode == 'cold':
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
cache = work / 'profil/.cache/kirari/engines'
before = cache_identity(cache)
old_verdicts = {p.name: p.read_bytes() for p in cache.glob('rife-natif-*.verdict')}
env = player_environment(work)
env.pop('LD_LIBRARY_PATH', None)
env.pop('LD_PRELOAD', None)
cmd = json.loads((base / 'manifest.json').read_text())['argv']
cmd[0] = str(source_bin / 'kirari')
stats, log, bench = (case / f'lecture.{suffix}' for suffix in ('tsv', 'log', 'toml'))
for prefix, val in (('--data-dir=', work / 'reglages'), ('--stats=', stats), ('--bench-out=', bench), ('--seconds=', 3)):
    cmd = [prefix + str(val) if arg.startswith(prefix) else arg for arg in cmd]
if mode == 'tfix':
    cmd.append('--tfix-native')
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
with bench.open('rb') as f:
    data = tomllib.load(f)
assert any(s['name'].startswith('moteur RIFE fusionné') and s['count'] for s in data['gpu_stage'])
assert any('TemporalFix fusionné fenêtre' in s['name'] and s['count'] for s in data['gpu_stage'])
verdicts = {p.name: p.read_bytes() for p in cache.glob('rife-natif-*.verdict')}
assert all(verdicts[name] == value for name, value in old_verdicts.items())
if mode == 'cold':
    assert verdicts.keys() - old_verdicts.keys() and 'RIFE natif repris du verdict gardé' not in text
    assert 'RIFE natif : ' in text and 'réseaux réglés couche par couche' in text
else:
    assert verdicts == old_verdicts and 'RIFE natif repris du verdict gardé' in text
if mode == 'tfix':
    assert 'TemporalFix natif' in text and 'TemporalFix natif refusé' not in text
result.update(verdicts=sorted(verdicts), reused=mode != 'cold')
write_json(case / 'result.json', result)
print(json.dumps(result), flush=True)
