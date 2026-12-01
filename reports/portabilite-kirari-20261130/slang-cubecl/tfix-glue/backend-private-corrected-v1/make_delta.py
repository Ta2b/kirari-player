"""Produire le delta des trois corrections sur le backend révisé et le patch RC11 complet."""
import difflib
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

job=Path(__file__).resolve().parent;root=job.parents[4]
base=root/'build/chantier-nvidia/upgrade-11.5-20261130/rc115-stack-only-candidate'
prior=job.parent/'backend-private-reviewed';old_overlay=prior/'overlay';overlay=job/'overlay'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(prior/'rc11-tfix-vulkan-reviewed.patch')=='608a38e88d9d47edb85a4794084a70cddda3cc4364dc8864e8fe20eca94f3d07'

def create(label,baseline):
    chunks=[];records=[]
    for p in sorted(overlay.rglob('*')):
        if not p.is_file():continue
        rel=p.relative_to(overlay).as_posix();old=baseline(rel)
        a=old.read_text().splitlines(keepends=True) if old.exists() else []
        b=p.read_text().splitlines(keepends=True)
        if a==b:continue
        chunks+=list(difflib.unified_diff(a,b,fromfile='a/'+rel if old.exists() else '/dev/null',tofile='b/'+rel,n=3))
        records.append({'file':rel,'base_sha256':sha(old) if old.exists() else None,'overlay_sha256':sha(p)})
    patch=job/(label+'.patch');patch.write_text(''.join(chunks))
    with tempfile.TemporaryDirectory(dir=job,prefix='apply-check-') as temp:
        stage=Path(temp)
        for row in records:
            rel=row['file'];p=stage/rel;p.parent.mkdir(parents=True,exist_ok=True)
            src=baseline(rel)
            if src.exists():shutil.copyfile(src,p)
        command=['patch','--batch','--fuzz=0','-p1','-d',str(stage),'-i',str(patch)]
        with (job/(label+'.check.log')).open('w') as log:
            subprocess.run(command+['--dry-run'],stdout=log,stderr=subprocess.STDOUT,check=True)
            subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
        for row in records:assert sha(stage/row['file'])==row['overlay_sha256'],row
    return {'patch':patch.name,'patch_sha256':sha(patch),'apply_byte_exact':True,'files':records}

delta=create('corrected-delta',lambda rel:(old_overlay/rel) if (old_overlay/rel).is_file() else base/rel)
combined=create('rc11-tfix-vulkan-corrected',lambda rel:base/rel)
(job/'patch-manifest.json').write_text(json.dumps({'base':str(base),'prior_patch_sha256':sha(prior/'rc11-tfix-vulkan-reviewed.patch'),
                                                  'delta':delta,'combined':combined},indent=2)+'\n')
for row in (delta,combined):print('CPU PASS',row['patch'],len(row['files']),'fichiers',row['patch_sha256'])
