"""Codegen Release ciblé de toutes les TU modifiées, deux jobs CPU, aucun relink ni GPU."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

job=Path(__file__).resolve().parent;root=job.parents[4];over=job/'overlay/src'
up=root/'build/chantier-nvidia/upgrade-11.5-20261130';build=up/'build';base=up/'rc115-stack-only-candidate/src';old=up/'src/src'
rows=json.loads((build/'compile_commands.json').read_text())
targets=[('gpu/vulkan/backend/tfix_fused_engine.cpp','vulkan_backend.cpp'),('gpu/vulkan/backend/vulkan_tfix_fused.cpp','vulkan_backend.cpp'),
         ('gpu/vulkan/backend/vulkan_backend.cpp','vulkan_backend.cpp'),('app/play/chain_temporal.cpp','chain_temporal.cpp'),
         ('app/play/upscale_temporal.cpp','upscale_temporal.cpp'),('app/play/player_run.cpp','player_run.cpp'),
         ('app/play/stage_fallback.cpp','stage_fallback.cpp')]
dest=job/'objects';dest.mkdir(exist_ok=True)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def compile_target(target):
    rel,source=target;row=next(r for r in rows if Path(r['file']).name==source)
    name=Path(rel).stem;obj=dest/(name+'.o');log=dest/(name+'.log')
    args=[];skip=False
    for x in shlex.split(row['command']):
        if skip:skip=False;continue
        if x=='-o':args+=['-o',str(obj)];skip=True;continue
        if x==row['file']:args.append(str(over/rel));continue
        args.append(x.replace(str(old),str(base)))
    args.insert(1,f'-I{over}');args+=['-Werror']
    with log.open('w') as f:
        f.write(shlex.join(args)+'\n');f.flush();p=subprocess.run(args,cwd=build,stdout=f,stderr=subprocess.STDOUT)
    rec={'file':rel,'source_sha256':sha(over/rel),'returncode':p.returncode,'log':log.name}
    if p.returncode==0:rec.update(object=obj.name,object_sha256=sha(obj),bytes=obj.stat().st_size)
    print(rel,p.returncode,flush=True);return rec

with ThreadPoolExecutor(max_workers=2) as pool:records=list(pool.map(compile_target,targets))
(dest/'receipt.json').write_text(json.dumps(records,indent=2)+'\n')
raise SystemExit(int(any(x['returncode'] for x in records)))
