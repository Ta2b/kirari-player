"""Recompile uniquement 3 consommateurs du header privé + chargeur app, CPU Release exact."""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess


job=Path(__file__).resolve().parent
root=job.parents[4]
up=root/'build/chantier-nvidia/upgrade-11.5-20261130'
build=up/'build'
old=job.parent/'backend-private-corrected-v1'
reviewed=job.parent/'backend-private-reviewed'
new=job/'overlay/src'
out=job/'objects-v2'
out.mkdir()


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


records=[]
sources=[('gpu/vulkan/backend/'+x, old/'relink-logs'/f'{x}.o.compile.log') for x in
         ('tfix_fused_engine.cpp','vulkan_tfix_fused.cpp','vulkan_backend.cpp')]
sources.append(('app/play/chain_temporal.cpp',reviewed/'objects/chain_temporal.log'))
for rel,log in sources:
    source=(new/rel if (new/rel).is_file() else old/'overlay/src'/rel)
    obj=out/(source.name+'.o');cmd=shlex.split(log.read_text().splitlines()[0]);args=[];skip=False
    for token in cmd:
        if skip:skip=False;continue
        if token=='-o':args.extend((token,str(obj)));skip=True;continue
        if token=='-I'+str(reviewed/'overlay/src'):args.append('-I'+str(old/'overlay/src'));continue
        if token.endswith('/'+rel):args.append(str(source));continue
        args.append(token)
    args.insert(1,'-I'+str(new))
    assert args.count('-c')==1 and '-Werror' in args and '-O3' in args
    with (out/(source.name+'.compile.log')).open('x') as f:
        f.write(shlex.join(args)+'\n');f.flush();subprocess.run(args,cwd=build,stdout=f,stderr=subprocess.STDOUT,check=True)
    records.append({'source':str(source),'source_sha256':sha(source),'historical_command_sha256':sha(log),
                    'object':str(obj),'object_sha256':sha(obj),'bytes':obj.stat().st_size})
with (job/'compile-receipt-v2.json').open('x') as f:json.dump({'gpu':False,'objects':records},f,indent=2);f.write('\n')
print('CPU PASS: four affected Release TUs, -Werror; no GPU, no relink')
