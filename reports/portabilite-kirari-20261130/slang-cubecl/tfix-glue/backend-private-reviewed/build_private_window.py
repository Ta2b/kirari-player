"""Relie le harnais privé aux archives RAM déjà reconstruites ; CPU seulement."""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

job=Path(__file__).resolve().parent;root=job.parents[4];over=job/'overlay/src'
up=root/'build/chantier-nvidia/upgrade-11.5-20261130';build=up/'build';base=up/'rc115-stack-only-candidate/src';old=up/'src/src'
rec=json.loads((job/'relink-receipt.json').read_text());scratch=Path(rec['scratch']);obj=scratch/'objects/private_window.cpp.o';output=scratch/'private_window'
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
for f in rec['outputs'].values():assert sha(f['path'])==f['sha256'],'archive/binaire relink modifié'
row=next(r for r in json.loads((build/'compile_commands.json').read_text()) if Path(r['file']).name=='onnx_info_main.cpp')
args=[];skip=False
for x in shlex.split(row['command']):
    if skip:skip=False;continue
    if x=='-o':args+=['-o',str(obj)];skip=True;continue
    if x==row['file']:args.append(str(job/'private_window.cpp'));continue
    args.append(x.replace(str(old),str(base)))
args.insert(1,f'-I{over}');args.insert(2,f'-I{scratch}/spirv');args+=['-Werror']
def run(argv,name):
    with (job/'relink-logs'/name).open('w') as f:
        f.write(shlex.join(argv)+'\n');f.flush();subprocess.run(argv,cwd=build,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=120)
run(args,'private_window.compile.log')
line=subprocess.check_output(['ninja','-C',str(build),'-t','commands','kirari_onnx_info'],text=True).splitlines()[-1]
cmd=shlex.split(line);assert cmd[:2]==[':','&&'] and cmd[-2:]==['&&',':']
args=[];skip=False
for x in cmd[2:-2]:
    if skip:skip=False;continue
    if x=='-o':args+=['-o',str(output)];skip=True;continue
    if x.startswith('-Wl,--dependency-file='):continue
    if x.endswith('onnx_info_main.cpp.o'):args.append(str(obj));continue
    if Path(x).name in ('libkirari_vk_backend.a','libkirari_vk_compute.a'):args.append(rec['outputs'][Path(x).name]['path']);continue
    args.append(x)
run(args,'private_window.link.log');run([str(output),'--help'],'private_window.help.log')
rec['private_window']={'path':str(output),'sha256':sha(output),'source_sha256':sha(job/'private_window.cpp'),'bytes':output.stat().st_size,'cpu_help':True,'gpu':False}
rec['scratch_bytes']=sum(p.stat().st_size for p in scratch.rglob('*') if p.is_file());assert rec['scratch_bytes']<500*1024*1024
(job/'relink-receipt.json').write_text(json.dumps(rec,indent=2)+'\n')
print('CPU PASS private_window compile/link/help',rec['private_window'])
