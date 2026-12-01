"""Diff textuel reproductible entre overlay privé et base RC11 exacte, sans modifier la base."""
import difflib
import hashlib
import json
from pathlib import Path
import subprocess

job=Path(__file__).resolve().parent;root=job.parents[4]
base=root/'build/chantier-nvidia/upgrade-11.5-20261130/rc115-stack-only-candidate'
overlay=job/'overlay'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
chunks=[];records=[]
for p in sorted(overlay.rglob('*')):
    if not p.is_file():continue
    rel=p.relative_to(overlay).as_posix();old=base/rel
    a=old.read_text().splitlines(keepends=True) if old.exists() else []
    b=p.read_text().splitlines(keepends=True)
    if a==b:continue
    chunks+=list(difflib.unified_diff(a,b,fromfile='a/'+rel if old.exists() else '/dev/null',tofile='b/'+rel,n=3))
    records.append({'file':rel,'base_sha256':sha(old) if old.exists() else None,'overlay_sha256':sha(p)})
patch=job/'rc11-tfix-vulkan-private.patch';patch.write_text(''.join(chunks))
with (job/'patch-check.log').open('w') as f:
    result=subprocess.run(['patch','--dry-run','--batch','-p1','-d',str(base),'-i',str(patch)],stdout=f,stderr=subprocess.STDOUT)
(job/'patch-manifest.json').write_text(json.dumps({'base':str(base),'patch_sha256':sha(patch),'dry_run_returncode':result.returncode,'files':records},indent=2)+'\n')
if result.returncode:raise SystemExit(result.returncode)
print('CPU PASS : patch dry-run contre RC11,',len(records),'fichiers, SHA',sha(patch))
