"""Cache chaud réel après import signé GMFSS ; mêmes octets et aucune invocation du constructeur."""
import json
from pathlib import Path
import sys
import time
import tomllib

root = Path('/home/ta2b/Documents/Ultimate-Anime-VideoPlayer')
sys.path.insert(0, str(root / 'tools/bench'))
from nvidia_prebuilt_e2e import essai_exclusif, first_frame, player_environment, player_run, prepared, write_json
from nvidia_prebuilt_reuse import cache_identity, IMPORTED

work, _, _ = prepared(Path(sys.argv[1]))
case = work / 'runs/gmfss-fixture-signed'
env = player_environment(case)
env.pop('LD_LIBRARY_PATH', None)
env.pop('LD_PRELOAD', None)
cache = Path(env['XDG_CACHE_HOME']) / 'kirari/engines'
before = cache_identity(cache)
cmd = json.loads((case/'command.json').read_text())
stats, log, bench = (case/f'warm.{suffix}' for suffix in ('tsv','log','toml'))
for prefix,value in (('--stats=',stats),('--bench-out=',bench)):
    cmd=[prefix+str(value) if arg.startswith(prefix) else arg for arg in cmd]
assert '--trt-cache-only' in cmd
write_json(case/'warm-command.json',cmd)
with essai_exclusif():
    t0=time.monotonic_ns()//1000
    player_run(cmd,log,240,env)
    t1=time.monotonic_ns()//1000
text=log.read_text(errors='replace')
assert not IMPORTED.search(text) and 'construction de aji-v3-' not in text
assert 'constructeur désactivé' in text and 'GMFSS union natif indisponible' not in text
assert cache_identity(cache)==before
assert 'GMFSS union : à chaque instant' in text
with bench.open('rb') as f:
    data=tomllib.load(f)
assert any('GMFSS' in s['name'] and s['count'] for s in data['gpu_stage'])
result=first_frame(stats,t0,t1)
assert result['first_visible_ms'] is not None
write_json(case/'warm-result.json',result)
print('GMFSS cache chaud : plans inchangés, exécution réelle.')
