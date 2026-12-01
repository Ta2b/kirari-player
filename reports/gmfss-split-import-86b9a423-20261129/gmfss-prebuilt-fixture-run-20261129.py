"""Signed test fixtures only: actual old plans, not an assertion of historical production provenance."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import tomllib

root = Path('/home/ta2b/Documents/Ultimate-Anime-VideoPlayer')
sys.path.insert(0, str(root / 'tools/bench'))
from nvidia_prebuilt_e2e import (consumer_bin, essai_exclusif, first_frame, manufacture, player_environment,
                                player_run, prepared, sha, write_json)
from nvidia_prebuilt_reuse import cache_identity, IMPORTED

work, metadata, key = prepared(Path(sys.argv[1]))
mode = sys.argv[2]
base = Path('/tmp/kirari-prewarm-v6-gmfss-warm-20261129')
base_cache = base / 'profil/.cache/kirari/engines'
rows = [
    ('6910bf1398905ddb6404817d13bf94044d8e78d0e075d5ed44fb4f5c85c6ca08', '65a6052208c2f737cb1707609516161f8f8faf65a50e2accdc3eaa6a16746005'),
    ('1206ef13cc5cc919969421f474a893b0a32d9b8ebd43a54b71bc79391ccdfe89', '1691e70b34d538574fdd3bde791817f82ac585ddecdb30d20ccbbb48fc6d0d03'),
    ('ecc934ab9fe847ecc2d89740bcbc1cb238a4e856d2772485258406d199a06c0a', '127f80a6fb1c5c6c7570292a4486e068899515ce5558195f213af43ca3f89c01'),
    ('bea66ef426e24207fd455f76e64fa71106a5208b505e3b366d6a793c2da6c967', '1fc40b0a92ecc83dce0dec09c6b23355192b80d48ca959d9d6e2e0a84a6e71e2'),
]
local = [f'aji-v3-{x}.engine' for x, _ in rows]
portable = [f'kirari-prebuilt-v1-{x}.engine' for _, x in rows]
tag = f'gmfss-fixture-{mode}'
production = mode == 'producer'
fresh_signed = mode == 'signed'
bundle = work / ('gmfss-prebuilt-production' if production or fresh_signed else f'{tag}-bundle')
partial = mode.startswith(('red', 'green'))
selected = [(0, 0)] if partial else [(i, i) for i in range(4)] if mode == 'all' else [(0, 1)]
def sign(packet):
    subprocess.run([str(root / 'tools/release/sign-file.sh'), str(packet / 'plans.toml')],
                   env={**os.environ, 'AJP_UPDATE_KEY': str(key)}, check=True)

if not production and not fresh_signed:
    subprocess.run([sys.executable, str(root / 'tools/release/make_prebuilt_bundle.py'), 'create',
                    '--tag', metadata['tag'], '--out', str(bundle),
                    *(f'{portable[i]}={base_cache / local[j]}' for i, j in selected)], check=True)
    sign(bundle)
case = work / 'runs' / tag
case.mkdir(parents=True)
bindir = work / 'producer-bin' if production else consumer_bin(work, tag, metadata, bundle)
(bindir / 'models').symlink_to((root / 'build/lecteur-zml/src/app/models').resolve(strict=True),
                              target_is_directory=True)
cache_dir = case / 'profil/.cache/kirari'
def copy_immutable(source, destination):
    # Plans et graphes de ces profils de banc sont immuables ; le lecteur publie par renommage atomique.
    # Les reçus et autres fichiers d'état sont des copies indépendantes.
    if Path(source).suffix in ('.onnx', '.span8', '.engine'):
        os.link(source, destination)
        return destination
    return shutil.copy2(source, destination)

shutil.copytree(base / 'profil/.cache/kirari/modeles', cache_dir / 'modeles', copy_function=copy_immutable)
cache = cache_dir / 'engines'
cache.mkdir()
for engine in base_cache.glob('*.engine'):
    if engine.name not in local:
        copy_immutable(engine, cache / engine.name)
        shutil.copy2(Path(str(engine) + '.sha256'), cache / (engine.name + '.sha256'))
# Le repli RIFE reste effectivement utilisable quand une pièce GMFSS manque.
rife_cache = Path('/tmp/kirari-64af-rife422-long165-A-20261129/profil/.cache/kirari/engines')
for engine in rife_cache.glob('*.engine'):
    if engine.name not in local and not (cache / engine.name).exists():
        copy_immutable(engine, cache / engine.name)
        shutil.copy2(Path(str(engine) + '.sha256'), cache / (engine.name + '.sha256'))
if production:
    timing = base_cache / 'aji-timing-05582e8ec9ee3ff0.cache'
    shutil.copy2(timing, cache / timing.name)
    write_json(case / 'timing-seed.json', {'source': str(timing), 'sha256': sha(timing), 'bytes': timing.stat().st_size})
shutil.copytree(base / 'reglages', case / 'reglages')
env = player_environment(case)
env.pop('LD_LIBRARY_PATH', None)
env.pop('LD_PRELOAD', None)
before = cache_identity(cache)
assert not set(local) & before.keys()
stats, log, bench = (case / f'lecture.{suffix}' for suffix in ('tsv', 'log', 'toml'))
cmd = json.loads((base / 'manifest.json').read_text())['argv']
cmd = [str(bindir / 'kirari'), *cmd[1:]]
for prefix, value in (('--data-dir=', case / 'reglages'), ('--stats=', stats), ('--bench-out=', bench),
                      ('--seconds=', 3 if mode in ('all', 'producer', 'signed') else 1)):
    cmd = [prefix + str(value) if arg.startswith(prefix) else arg for arg in cmd]
if not production:
    cmd.append('--trt-cache-only')
write_json(case / 'command.json', cmd)
with essai_exclusif():
    t0 = time.monotonic_ns() // 1000
    player_run(cmd, log, 1200 if production else 240, env)
    t1 = time.monotonic_ns() // 1000
result = first_frame(stats, t0, t1)
text = log.read_text(errors='replace')
after = cache_identity(cache)
if not production:
    assert 'constructeur désactivé' in text and 'construction de aji-v3-' not in text
assert all(after[k] == v for k, v in before.items())
result.update(imported=sorted(set(IMPORTED.findall(text))), new_plans={k: v for k, v in after.items() if k not in before})
write_json(case / 'result.json', result)
if partial:
    fallback = text.index('GMFSS union natif indisponible')
    assert f'plan préconstruit {portable[0]} validé' in text[:fallback], 'pair signed plan refused by native builder'
    assert sha(cache / local[0]) == sha(base_cache / local[0])
elif mode in ('all', 'producer', 'signed'):
    assert set(result['new_plans']) == set(local)
    if production:
        assert not result['imported']
        assert all(f'construction de {k}' in text for k in local)
    else:
        assert set(result['imported']) == set(portable)
        reference = work / 'runs/gmfss-fixture-producer/profil/.cache/kirari/engines' if fresh_signed else base_cache
        assert all(sha(cache / k) == sha(reference / k) for k in local)
    assert 'GMFSS union natif indisponible' not in text and '.gmfsspair' in text and '.gmfssfused' in text
    assert 'GMFSS union : à chaque instant' in text and result['first_visible_ms'] is not None
    with bench.open('rb') as stream:
        data = tomllib.load(stream)
    assert any('GMFSS' in stage['name'] and stage['count'] for stage in data['gpu_stage'])
    if production:
        manufacture(work, log, cache, bundle, True)
        sign(bundle)
else:
    assert 'contrat du plan préconstruit différent' in text and not result['new_plans'] and not result['imported']
print('Fixture GMFSS validée :', mode)
