"""Binaire de banc séparé activateur/injecteur et module revu inchangé; CPU seulement."""
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess

job=Path(__file__).resolve().parent;root=job.parents[4];over=job/'overlay/src'
up=root/'build/chantier-nvidia/upgrade-11.5-20261130';build=up/'build';base=up/'rc115-stack-only-candidate/src';old=up/'src/src'
rec=json.loads((job/'relink-receipt.json').read_text());scratch=Path(rec['scratch'])
assert scratch.parent==Path('/dev/shm') and scratch.name.startswith('kirari-tfix-vk-reviewed.')
assert rec['reviewed_patch_sha256']=='608a38e88d9d47edb85a4794084a70cddda3cc4364dc8864e8fe20eca94f3d07' and not rec['gpu']
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def report(argv,label):
    with (job/'relink-logs'/(label+'.log')).open('w') as f:
        f.write(shlex.join(argv)+'\n');f.flush();subprocess.run(argv,cwd=build,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=120)
for row in rec['outputs'].values():assert sha(row['path'])==row['sha256']
rows=json.loads((build/'compile_commands.json').read_text());objects=[];sources=[]
folder=scratch/'diagnostic-objects';folder.mkdir()
for name in ('player_engines.cpp','upscale_temporal.cpp'):
    source=job/'diagnostic-src'/name;output=folder/(name+'.o');row=next(r for r in rows if Path(r['file']).name==name)
    args=[];skip=False
    for x in shlex.split(row['command']):
        if skip:skip=False;continue
        if x=='-o':args+=['-o',str(output)];skip=True;continue
        if x==row['file']:args.append(str(source));continue
        args.append(x.replace(str(old),str(base)))
    args.insert(1,f'-I{over}');args+=['-Werror'];report(args,'diagnostic-'+name+'.compile')
    objects.append(output);sources.append({'source':str(source),'source_sha256':sha(source),'object_sha256':sha(output)})
archive=scratch/'libkirari_app_diagnostic.a';reviewed=Path(rec['outputs']['libkirari_app.a']['path']);shutil.copyfile(reviewed,archive)
old_members=subprocess.check_output(['ar','t',str(reviewed)],text=True).splitlines()
assert len(old_members)==len(set(old_members)) and set(p.name for p in objects)<=set(old_members)
report(['ar','rcs',str(archive),*map(str,objects)],'diagnostic-archive')
assert subprocess.check_output(['ar','t',str(archive)],text=True).splitlines()==old_members
line=subprocess.check_output(['ninja','-C',str(build),'-t','commands','kirari'],text=True).splitlines()[-1]
cmd=shlex.split(line);assert cmd[:2]==[':','&&'] and cmd[-2:]==['&&',':']
out=scratch/'kirari-tfix-vk-diagnostic';args=[];skip=False
for x in cmd[2:-2]:
    if skip:skip=False;continue
    if x=='-o':args+=['-o',str(out)];skip=True;continue
    if x.startswith('-Wl,--dependency-file='):continue
    if x=='src/app/libkirari_app.a':args.append(str(archive));continue
    args.append(x)
report(args,'diagnostic-reader.link');report([str(out),'--version'],'diagnostic-reader.version')
marker=b'TFIX_VK_PRIVATE_INJECTION';opt=b'KIRARI_AB_TFIX_VK_PRIVATE';inject=b'KIRARI_AB_TFIX_VK_INJECT'
assert all(token in out.read_bytes() for token in (marker,opt,inject))
assert all(token not in Path(rec['outputs']['kirari']['path']).read_bytes() for token in (marker,opt,inject))
assert sha(reviewed)==rec['outputs']['libkirari_app.a']['sha256']
rec['diagnostic_reader']={'path':str(out),'sha256':sha(out),'bytes':out.stat().st_size,'sources':sources,
                          'archive_sha256':sha(archive),'distinct_test_only':True,'gpu':False}
rec['scratch_bytes']=sum(p.stat().st_size for p in scratch.rglob('*') if p.is_file());assert rec['scratch_bytes']<500*1024*1024
(job/'relink-receipt.json').write_text(json.dumps(rec,indent=2)+'\n')
print('CPU PASS diagnostic app',out,rec['diagnostic_reader']['sha256'])
