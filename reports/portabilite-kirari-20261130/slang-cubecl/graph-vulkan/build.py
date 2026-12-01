"""Compiler un seul TU de banc et le lier aux archives Vulkan RC11 déjà produites (CPU uniquement)."""
import json
from pathlib import Path
import shlex
import subprocess

job=Path(__file__).resolve().parent
root=job.parents[3]
up=root/'build/chantier-nvidia/upgrade-11.5-20261130'
build=up/'build';old=up/'src/src';base=up/'rc115-stack-only-candidate/src'
row=next(x for x in json.loads((build/'compile_commands.json').read_text()) if Path(x['file']).name=='onnx_info_main.cpp')
args=[];skip=False
for x in shlex.split(row['command']):
    if skip:skip=False;continue
    if x=='-o':skip=True;continue
    if x==row['file']:args.append(str(job/'vkgraph.cpp'));continue
    args.append(x.replace(str(old),str(base)))
args+=['-Werror','-o',str(job/'vkgraph.o')]
def run(argv,name):
    with (job/name).open('w') as f:
        f.write(shlex.join(argv)+'\n');f.flush();subprocess.run(argv,cwd=build,stdout=f,stderr=subprocess.STDOUT,check=True)
run(args,'compile.log')
line=subprocess.check_output(['ninja','-C',str(build),'-t','commands','kirari_onnx_info'],text=True).splitlines()[-1]
cmd=shlex.split(line);assert cmd[:2]==[':','&&'] and cmd[-2:]==['&&',':']
args=[];skip=False
for x in cmd[2:-2]:
    if skip:skip=False;continue
    if x=='-o':args+=['-o',str(job/'vkgraph')];skip=True;continue
    if x.startswith('-Wl,--dependency-file='):continue
    if x.endswith('onnx_info_main.cpp.o'):args.append(str(job/'vkgraph.o'));continue
    args.append(x)
run(args,'link.log')
print('compile/link CPU PASS')
