"""Réutilise des plans GMFSS qualifiés dans un profil isolé; aucun constructeur ni cache utilisateur."""
import json, os, shutil, sys, time, tomllib
from pathlib import Path
root=Path('/home/ta2b/Documents/Ultimate-Anime-VideoPlayer')
sys.path.insert(0,str(root/'tools/bench'))
from nvidia_prebuilt_e2e import essai_exclusif, first_frame, player_environment, player_run, write_json
from nvidia_prebuilt_reuse import cache_identity, IMPORTED
base=Path('/tmp/kirari-gmfss-contract-20261129/runs/gmfss-fixture-signed')
work=Path('/tmp/kirari-gmfss-mix-cache-20261129')
mode=sys.argv[1]; source_bin=Path(sys.argv[2]); seconds=int(sys.argv[3]) if len(sys.argv)>3 else 3
if not work.exists():
    work.mkdir()
    def copy_immutable(source,dest):
        if Path(source).suffix in ('.onnx','.span8','.engine'):
            os.link(source,dest); return dest
        return shutil.copy2(source,dest)
    shutil.copytree(base/'profil/.cache/kirari',work/'profil/.cache/kirari',copy_function=copy_immutable)
    shutil.copytree(base/'reglages',work/'reglages')
case=work/mode; case.mkdir()
bindir=case/'bin'; bindir.mkdir()
for name in ('kirari','kirari_backend_tensorrt.so','kirari_backend_vulkan.so'):
    src=source_bin/name; dst=bindir/name
    if src.stat().st_dev==bindir.stat().st_dev: os.link(src,dst)
    else: shutil.copy2(src,dst)
(bindir/'models').symlink_to((root/'build/lecteur-zml/src/app/models').resolve(strict=True),target_is_directory=True)
cache=work/'profil/.cache/kirari/engines'
prior_hints={p.name:p.read_bytes() for p in cache.glob('gmfss-mix-*.verdict')}
if mode=='bad':
    files=sorted(cache.glob('gmfss-mix-*.verdict'))
    assert len(files)==2
    for path in files:
        saved=path.read_text()
        (case/path.name).write_text(saved)
        fields=saved.splitlines()
        assert len(fields)==3 and fields[1].startswith('db ')
        if len(fields[2].split())==3:
            fields[1]='db 199'
            path.write_text('\n'.join(fields)+'\n')
        else:
            path.write_text('verdict coupé\n')
env=player_environment(work); env.pop('LD_LIBRARY_PATH',None); env.pop('LD_PRELOAD',None)
env.pop('KIRARI_AB_GMFSS_PACKED_SPLATS',None)
if mode=='forcing-final': env['KIRARI_AB_GMFSS_GRID_TAIL']='1'
before=cache_identity(cache)
cmd=json.loads((base/'command.json').read_text()); cmd=[str(bindir/'kirari'),*cmd[1:]]
stats,log,bench=(case/f'lecture.{suffix}' for suffix in ('tsv','log','toml'))
for prefix,value in (('--data-dir=',work/'reglages'),('--stats=',stats),('--bench-out=',bench),('--seconds=',seconds)):
    cmd=[prefix+str(value) if x.startswith(prefix) else x for x in cmd]
assert '--trt-cache-only' in cmd
write_json(case/'command.json',cmd)
with essai_exclusif():
    t0=time.monotonic_ns()//1000; player_run(cmd,log,240,env); t1=time.monotonic_ns()//1000
text=log.read_text(errors='replace'); result=first_frame(stats,t0,t1)
assert not IMPORTED.search(text) and 'construction de aji-v3-' not in text
assert 'GMFSS union : à chaque instant' in text and 'GMFSS union natif indisponible' not in text
assert cache_identity(cache)==before and result['first_visible_ms'] is not None
with bench.open('rb') as f:
    data=tomllib.load(f)
assert any('GMFSS' in s['name'] and s['count'] for s in data['gpu_stage'])
hints=sorted(p.name for p in cache.glob('gmfss-mix-*.verdict'))
result.update(hints=hints)
write_json(case/'result.json',result)
print(json.dumps(result),flush=True)
if mode in ('red','cold'):
    assert len(hints)==2, 'the two positive mix verdicts were not persisted'
if mode.startswith('warm'):
    assert text.count('mélange repris du verdict')==2, 'the two mix decisions were not revalidated'
if mode=='bad':
    assert 'verdict non confirmé' in text and 'mélange repris du verdict' not in text
    assert len(hints)==2
    assert all(p.read_text().startswith('kirari-gmfss-mix 1\n') and 'db 199' not in p.read_text()
               for p in cache.glob('gmfss-mix-*.verdict'))
if mode.startswith('new-version'):
    assert len(set(hints)-prior_hints.keys())==2 and 'mélange repris du verdict' not in text
    assert all((cache/name).read_bytes()==data for name,data in prior_hints.items())
if mode=='forcing-final':
    assert 'mélange repris du verdict' not in text and set(hints)==prior_hints.keys()
    assert all((cache/name).read_bytes()==data for name,data in prior_hints.items())
