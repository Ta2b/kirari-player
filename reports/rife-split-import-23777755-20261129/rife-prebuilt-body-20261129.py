"""Import du vrai corps d'encodeur hybride Lite 1080p, avec les autres plans locaux déjà valides."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

root = Path('/home/ta2b/Documents/Ultimate-Anime-VideoPlayer')
sys.path.insert(0, str(root / 'tools/bench'))
from nvidia_prebuilt_e2e import (consumer_bin, essai_exclusif, first_frame, manufacture,
                                player_environment, player_run, prepared, sha, write_json)
from nvidia_prebuilt_reuse import cache_identity, IMPORTED

work, metadata, key = prepared(Path(sys.argv[1]))
producer = Path('/tmp/kirari-rife-contract-body1080-warm-20261129')
base = Path('/tmp/kirari-64af-rife422-long165-A-20261129')
producer_cache = producer / 'profil/.cache/kirari/engines'
bundle = work / 'prebuilt-rife-body'
manufacture(work, producer / 'lecture.log', producer_cache, bundle, True)
subprocess.run([str(root / 'tools/release/sign-file.sh'), str(bundle / 'plans.toml')],
               env={**os.environ, 'AJP_UPDATE_KEY': str(key)}, check=True)
case = work / 'runs/rife-body-signed'
case.mkdir()
bindir = consumer_bin(work, case.name, metadata, bundle)
(bindir / 'models').symlink_to((root / 'build/lecteur-zml/src/app/models').resolve(strict=True),
                              target_is_directory=True)
shutil.copytree(base / 'profil/.cache/kirari', case / 'profil/.cache/kirari')
shutil.copytree(base / 'reglages', case / 'reglages')
env = player_environment(case)
env.pop('LD_LIBRARY_PATH', None)
env.pop('LD_PRELOAD', None)
cache = Path(env['XDG_CACHE_HOME']) / 'kirari/engines'
before = cache_identity(cache)
body = 'aji-v3-d1e0a6b45f6f0ed46b2ca89a3beeed5aa9644221ec4e72930e986095256cf717.engine'
portable = 'kirari-prebuilt-v1-091ed03f80e96c720b2cd5efa514de9e5f591fa88470c5448cfd136c22a639db.engine'
assert body not in before
stats, log = case / 'lecture.tsv', case / 'lecture.log'
cmd = json.loads((producer / 'manifest.json').read_text())['argv']
cmd = [str(bindir / 'kirari'), *cmd[1:]]
for prefix, value in (('--data-dir=', case / 'reglages'), ('--stats=', stats), ('--bench-out=', case / 'lecture.toml')):
    cmd = [prefix + str(value) if arg.startswith(prefix) else arg for arg in cmd]
cmd.append('--trt-cache-only')
write_json(case / 'command.json', cmd)
with essai_exclusif():
    t0 = time.monotonic_ns() // 1000
    player_run(cmd, log, 120, env)
    t1 = time.monotonic_ns() // 1000
result = first_frame(stats, t0, t1)
text = log.read_text(errors='replace')
after = cache_identity(cache)
assert 'constructeur désactivé' in text and 'construction de aji-v3-' not in text
assert set(IMPORTED.findall(text)) == {portable} and set(after) == {*before, body}
assert all(after[name] == pair for name, pair in before.items())
assert sha(cache / body) == sha(producer_cache / body)
assert 'RIFE Lite : encodeur hybride retenu, 16711680 codes identiques' in text
assert result['first_visible_ms'] is not None
result.update(body_sha256=sha(cache / body), body_bytes=(cache / body).stat().st_size)
write_json(case / 'result.json', result)
print('Corps Lite signé importé seul, encodeur hybride effectivement retenu à parité bit-identique.')
