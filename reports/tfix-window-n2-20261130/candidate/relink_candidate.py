"""Relink CPU ciblé A/B, sans réécrire aucun objet ou cache de la base RC11."""
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess

job=Path(__file__).resolve().parent
root=job.parents[2]
up=root/'build/chantier-nvidia/upgrade-11.5-20261130'
build=up/'build'
old=up/'src/src'
base=up/'rc115-stack-only-candidate/src'
candidate=job/'src'
runtime=up/'cert-exact-stage/stage'
out=job/'relink'
out.mkdir(exist_ok=False)
objects=out/'obj';objects.mkdir()
entries=json.loads((build/'compile_commands.json').read_text())
selected={
    'fused_keys.cpp','tensorrt_tfix_fused.cpp','tfix_fused_engine.cpp','tfix_fused_native.cpp','builder.cpp',
    'tensorrt_backend.cpp','tensorrt_gmfss_fused.cpp', # ABI interne de Tfix + seul TU stock divergent
}

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def execute(argv,log,cwd=build):
    with log.open('w') as f:
        f.write(shlex.join(map(str,argv))+'\n');f.flush()
        subprocess.run(list(map(str,argv)),cwd=cwd,stdout=f,stderr=subprocess.STDOUT,check=True)
    print(log.name,'PASS',flush=True)

for entry in entries:
    original=Path(entry['file'])
    name=original.name
    if name not in selected:continue
    rel=original.relative_to(old)
    source=candidate/rel if (candidate/rel).is_file() else base/rel
    args=shlex.split(entry['command'])
    # A et B utilisent le TU GMFSS stock ; son include n'a aucun changement de layout public.
    result=[args[0],'-I'+str(candidate)]
    if name=='tensorrt_tfix_fused.cpp':result.append('-DKIRARI_TRIAL_TFIX_HEAD_N2')
    skip=False
    for arg in args[1:]:
        if skip:skip=False;continue
        if arg=='-o':skip=True;continue
        if arg==str(original):result.append(str(source));continue
        result.append(arg.replace(str(old),str(base)))
    obj=objects/(name+'.o')
    result.extend(['-Werror','-o',str(obj)])
    execute(result,out/(name+'.compile.log'),Path(entry['directory']))
    selected.remove(name)
assert not selected, selected

# Remplacer les membres, pas ajouter une deuxième définition d'un symbole dans le lien.
archives={
    'src/prepare/libkirari_prepare.a':'builder.cpp.o',
    'src/gpu/libkirari_cuda_fused_keys.a':'fused_keys.cpp.o',
}
new_archives={}
for relative,member in archives.items():
    dst=out/Path(relative).name
    shutil.copy2(build/relative,dst)
    execute(['ar','r',dst,objects/member],out/(dst.name+'.replace.log'))
    assert subprocess.check_output(['ar','t',dst],text=True).splitlines().count(member)==1
    new_archives[relative]=dst

commands=subprocess.check_output(['ninja','-C',str(build),'-t','commands','kirari_backend_tensorrt'],text=True).splitlines()
command=shlex.split(commands[-1]); assert command[:2]==[':','&&'] and command[-2:]==['&&',':']
link=command[2:-2]
assert link[0]=='/usr/bin/c++' and '-shared' in link
records={}
for arm in 'AB':
    stage=out/arm/'stage';stage.mkdir(parents=True)
    # App identique : hardlink sans modification ; exécutable vu dans le répertoire de stage privé.
    import os
    os.link(runtime/'kirari',stage/'kirari')
    for entry in runtime.iterdir():
        if entry.name not in {'kirari','kirari_backend_tensorrt.so'}:
            (stage/entry.name).symlink_to(entry.resolve(),target_is_directory=entry.is_dir())
    output=stage/'kirari_backend_tensorrt.so'
    argv=[];skip=False
    for arg in link:
        if skip:skip=False;continue
        if arg=='-o':argv.extend(['-o',str(output)]);skip=True;continue
        if arg.startswith('-Wl,--dependency-file='):
            argv.append('-Wl,--dependency-file='+str(out/(arm+'.link.d')));continue
        if arg.startswith('-Wl,-rpath,'):
            argv.append('-Wl,-rpath,'+str(runtime));continue
        if arg.endswith('/lib/libnvinfer.so'):
            argv.append(str(runtime/'libnvinfer.so.11'));continue
        name=Path(arg).name
        if name=='tensorrt_gmfss_fused.cpp.o' or (arm=='B' and name in {
                'tensorrt_backend.cpp.o','tensorrt_tfix_fused.cpp.o','tfix_fused_engine.cpp.o','tfix_fused_native.cpp.o'}):
            argv.append(str(objects/name));continue
        if arm=='B' and arg in new_archives:
            argv.append(str(new_archives[arg]));continue
        argv.append(arg)
    execute(argv,out/(arm+'.link.log'))
    records[arm]={'stage':str(stage),'kirari_sha256':sha(stage/'kirari'),'backend_sha256':sha(output),'backend_bytes':output.stat().st_size}
    with (out/(arm+'.readelf.txt')).open('w') as f:
        subprocess.run(['readelf','-d',output],stdout=f,check=True)
    with (out/(arm+'.loader.txt')).open('w') as f:
        subprocess.run(['ldd',output],stdout=f,check=True,env={**os.environ,'LD_LIBRARY_PATH':str(runtime)+':/opt/cuda/lib64'})
    assert 'libnvinfer.so.11' in (out/(arm+'.readelf.txt')).read_text()
    assert str(runtime) in (out/(arm+'.loader.txt')).read_text()
assert records['A']['kirari_sha256']==records['B']['kirari_sha256'] and records['A']['backend_sha256']!=records['B']['backend_sha256']
(out/'manifest.json').write_text(json.dumps({'scope':'A stock RC11 relink ; B mêmes objets + candidat N2 ; CPU seulement',
  'app_stage':str(runtime),'sources':{p.name:sha(p) for p in candidate.rglob('*.cpp')},'arms':records},indent=2)+'\n')
