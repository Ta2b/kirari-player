"""Lien CPU du helper runtime réel avec les objets Release existants ; pas de GPU."""
import json
from pathlib import Path
import shlex
import subprocess

job=Path(__file__).resolve().parent;root=job.parents[4];over=job/'overlay/src'
up=root/'build/chantier-nvidia/upgrade-11.5-20261130';build=up/'build';base=up/'rc115-stack-only-candidate/src';old=up/'src/src'
rows=json.loads((build/'compile_commands.json').read_text())
row=next(r for r in rows if Path(r['file']).name=='stage_fallback.cpp')

def run(args,label):
    with (job/(label+'.log')).open('w') as stream:
        stream.write(shlex.join(args)+'\n');stream.flush()
        subprocess.run(args,cwd=build,stdout=stream,stderr=subprocess.STDOUT,check=True)

def compile_file(source,out):
    args=[];skip=False
    for x in shlex.split(row['command']):
        if skip:skip=False;continue
        if x=='-o':args+=['-o',str(out)];skip=True;continue
        if x==row['file']:args.append(str(source));continue
        if x.startswith('-O'):continue
        args.append(x.replace(str(old),str(base)))
    args.insert(1,f'-I{over}');args+=['-O2','-Werror'];run(args,out.stem)

stage=job/'stage_fallback-reviewed.o';test=job/'retreat_test.o';exe=job/'retreat_test'
compile_file(over/'app/play/stage_fallback.cpp',stage)
compile_file(job/'retreat_test.cpp',test)
cmd=shlex.split(subprocess.check_output(['ninja','-C',str(build),'-t','commands','kirari'],text=True).splitlines()[-1])
assert cmd[:2]==[':','&&'] and cmd[-2:]==['&&',':']
args=[];skip=False
for x in cmd[2:-2]:
    if skip:skip=False;continue
    if x=='-o':args+=['-o',str(exe)];skip=True;continue
    if x.startswith('-Wl,--dependency-file='):continue
    if x.endswith('/main.cpp.o'):args+=list(map(str,(test,stage)));continue
    args.append(x)
run(args,'retreat-link');run([str(exe)],'retreat-run')
print((job/'retreat-run.log').read_text().splitlines()[-1])
