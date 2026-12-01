"""Vérification ciblée RC11 overlay, uniquement -fsyntax-only ; aucun objet ni GPU."""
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
records=[]
for rel,source in targets:
    row=next(r for r in rows if Path(r['file']).name==source)
    args=[];skip=False
    for x in shlex.split(row['command']):
        if skip:skip=False;continue
        if x=='-o':skip=True;continue
        if x=='-c':continue
        if x==row['file']:args.append(str(over/rel));continue
        if x.startswith('-O'):continue
        args.append(x.replace(str(old),str(base)))
    args.insert(1,f'-I{over}');args+=['-fsyntax-only','-O0','-Werror']
    log=job/(Path(rel).name+'.syntax.log')
    with log.open('w') as f:
        f.write(shlex.join(args)+'\n');f.flush();p=subprocess.run(args,cwd=build,stdout=f,stderr=subprocess.STDOUT)
    records.append({'file':rel,'returncode':p.returncode,'log':log.name});print(rel,p.returncode,flush=True)
(job/'syntax.json').write_text(json.dumps(records,indent=2)+'\n')
raise SystemExit(int(any(x['returncode'] for x in records)))
