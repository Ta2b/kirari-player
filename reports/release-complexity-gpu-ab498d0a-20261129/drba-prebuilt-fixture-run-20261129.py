"""Signed test fixture; existing bytes are not a production provenance assertion."""
import json, os, shutil, subprocess, sys, time
from pathlib import Path
root = Path('/home/ta2b/Documents/Ultimate-Anime-VideoPlayer')
sys.path.insert(0, str(root / 'tools/bench'))
from nvidia_prebuilt_e2e import consumer_bin, essai_exclusif, first_frame, manufacture, player_environment, player_run, prepared, sha, write_json
from nvidia_prebuilt_reuse import cache_identity, IMPORTED
work, metadata, key = prepared(Path(sys.argv[1]))
mode = sys.argv[2]
base = Path('/tmp/kirari-release-stable-drba-20261129')
base_cache = base / 'profil/.cache/kirari/engines'
local = [f'aji-v3-{x}.engine' for x in (
    '2eba464c37d96235b96860d4e6bbdebfa7309dabe06ec0172a28ad85a42aebfe',
    '9b4099a8b6d1b3c1b4f5f9a506c395051347a65a0a0ed4a21b26ce38800edd29',
    '075dbfc663df22ecc33cf1d7df6006bc2ddfe9a35a4d5560ce2b0171d0f29732',
    '1a8ea7aa5b42a6821d10e04f0fb0d437e298dc2b03caafd91c40272947f633e2',
    '80bcc4db56e65837db2b9118eb39d69efaf718bedcb9bf2f78a8cef306aeb056')]
portable = [f'kirari-prebuilt-v1-{x}.engine' for x in (
    'c7375b35865b0242342e4c7d68a458914610c517f6618210ad2621cca5caac3b',
    'd94e021e55f91057bb1cdbe6d95040dab81fc736f7db951d8118a14169540a10',
    '46e9807c4645e057d444fc4a3609c0476d15c2ed07d44f7813958139c6a38c58',
    '4f9916dff0be6446403eef4f474c7240a38ff0f3dce48adade684c8f62abd8ad',
    'd9726ba9ce1dbd7970a276df18fa4239b1cd472eba333b213310e21996f6a59b')]
paths = [base_cache / x for x in local[:4]] + [Path('/home/ta2b/.cache/kirari/engines') / local[4]]
tag = f'drba-fixture-{mode}'
partial = mode.startswith(('red','green'))
production = mode == 'producer'
fresh_signed = mode == 'signed'
selected = [(0,0)] if partial else [(i,i) for i in range(4)] if mode == 'all' else [(0,1)] if mode == 'wrong' else [(0,0),(1,1),(2,2),(3,4),(4,4)]
bundle = work / ('drba-prebuilt-production' if production or fresh_signed else f'{tag}-bundle')
def sign():
    subprocess.run([str(root / 'tools/release/sign-file.sh'), str(bundle / 'plans.toml')], env={**os.environ, 'AJP_UPDATE_KEY': str(key)}, check=True)
if not production and not fresh_signed:
    subprocess.run([sys.executable, str(root / 'tools/release/make_prebuilt_bundle.py'), 'create', '--tag', metadata['tag'], '--out', str(bundle), *(f'{portable[i]}={paths[j]}' for i,j in selected)], check=True)
    sign()
case = work / 'runs' / tag
case.mkdir(parents=True)
bindir = work / 'producer-bin' if production else consumer_bin(work, tag, metadata, bundle)
(bindir / 'models').symlink_to((root / 'build/lecteur-zml/src/app/models').resolve(strict=True), target_is_directory=True)
cache_dir = case / 'profil/.cache/kirari'
def copy_immutable(source, dest):
    if Path(source).suffix in ('.onnx', '.span8', '.engine'):
        os.link(source, dest)
        return dest
    return shutil.copy2(source, dest)
shutil.copytree(base / 'profil/.cache/kirari/modeles', cache_dir / 'modeles', copy_function=copy_immutable)
cache = cache_dir / 'engines'; cache.mkdir()
rife_cache = Path('/tmp/kirari-64af-rife422-long165-A-20261129/profil/.cache/kirari/engines')
for src in (base_cache, rife_cache):
    for engine in src.glob('*.engine'):
        if engine.name not in local and not (cache / engine.name).exists():
            copy_immutable(engine, cache / engine.name)
            shutil.copy2(Path(str(engine)+'.sha256'),cache/(engine.name+'.sha256'))
if production:
    timing = base_cache / 'aji-timing-05582e8ec9ee3ff0.cache'
    shutil.copy2(timing, cache / timing.name)
    write_json(case/'timing-seed.json', {'source':str(timing),'sha256':sha(timing),'bytes':timing.stat().st_size})
shutil.copytree(base / 'reglages', case / 'reglages')
env = player_environment(case); env.pop('LD_LIBRARY_PATH', None); env.pop('LD_PRELOAD', None)
before = cache_identity(cache)
stats, log, bench = (case / f'lecture.{suffix}' for suffix in ('tsv','log','toml'))
cmd = json.loads((base / 'manifest.json').read_text())['argv']; cmd = [str(bindir/'kirari'), *cmd[1:]]
for prefix, value in (('--data-dir=',case/'reglages'),('--stats=',stats),('--bench-out=',bench),('--seconds=',3 if mode in ('all','planar','producer','signed') else 1),('--start=',222)):
    cmd = [prefix+str(value) if arg.startswith(prefix) else arg for arg in cmd]
if production:
    cmd.remove('--trt-cache-only')
write_json(case/'command.json',cmd)
with essai_exclusif():
    t0=time.monotonic_ns()//1000; player_run(cmd,log,1200 if production else 240,env); t1=time.monotonic_ns()//1000
result=first_frame(stats,t0,t1); text=log.read_text(errors='replace'); after=cache_identity(cache)
if not production:
    assert 'constructeur désactivé' in text and 'construction de aji-v3-' not in text
assert all(after[k]==v for k,v in before.items())
result.update(imported=sorted(set(IMPORTED.findall(text))),new_plans={k:v for k,v in after.items() if k not in before})
write_json(case/'result.json',result)
if partial:
    assert f'plan préconstruit {portable[0]} validé' in text, 'encoder signed plan refused'
    assert sha(cache/local[0])==sha(paths[0])
elif mode in ('all','planar'):
    assert 'DistilDRBA fusionné chargé' in text
    for i in ([0,1,2,3] if mode=='all' else [0,1,2,4]):
        assert f'plan préconstruit {portable[i]} validé' in text
        assert sha(cache/local[i])==sha(paths[i])
    if mode=='planar':
        assert not (cache/local[3]).exists() and 'bloc final HWC8 refusé, essai en plans' in text
elif mode=='wrong':
    assert not (cache/local[0]).exists() and portable[0] not in result['imported']
elif production or fresh_signed:
    assert 'DistilDRBA fusionné chargé' in text and set(result['new_plans']) == set(local[:4])
    if production:
        assert not result['imported'] and all(f'construction de {k}' in text for k in local[:4])
        manufacture(work, log, cache, bundle, True)
        sign()
    else:
        reference = work / 'runs/drba-fixture-producer/profil/.cache/kirari/engines'
        assert set(result['imported']) == set(portable[:4])
        assert all(sha(cache/k)==sha(reference/k) for k in local[:4])
print(json.dumps(result))
