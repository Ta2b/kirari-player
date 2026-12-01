"""Delta privé, appliquable exactement au correctif S1 (pas au main)."""
import difflib
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile


job=Path(__file__).resolve().parent
prior=job.parent/'backend-private-corrected-v1'
base=prior/'overlay'
new=job/'overlay'
patch=job/'tfix-private-levels-delta.patch'


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


rows=[]
chunks=[]
for dst in sorted(p for p in new.rglob('*') if p.is_file()):
    rel=str(dst.relative_to(new));src=base/rel
    assert src.is_file() and sha(src)!=sha(dst)
    lines=difflib.unified_diff(src.read_text().splitlines(keepends=True),dst.read_text().splitlines(keepends=True),
                              fromfile='a/'+rel,tofile='b/'+rel)
    chunks.extend(lines)
    rows.append({'file':rel,'base_sha256':sha(src),'overlay_sha256':sha(dst)})
assert len(rows)==3
with patch.open('x') as f:f.writelines(chunks)
with tempfile.TemporaryDirectory(prefix='kirari-tfix-levels-check-') as tmp:
    root=Path(tmp)
    for row in rows:
        rel=Path(row['file']);p=root/rel;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(base/rel,p)
    subprocess.run(['git','apply','--check',str(patch)],cwd=root,check=True)
    subprocess.run(['git','apply',str(patch)],cwd=root,check=True)
    assert all(sha(root/r['file'])==r['overlay_sha256'] for r in rows)
receipt={'scope':'CPU only, three files delta against corrected S1 private overlay, not main',
         'base_combined_patch_sha256':sha(prior/'rc11-tfix-vulkan-corrected.patch'),
         'patch_sha256':sha(patch),'apply_byte_exact':True,'files':rows}
with (job/'patch-receipt.json').open('x') as f:json.dump(receipt,f,indent=2);f.write('\n')
print('CPU PASS patch byte-exact',receipt['patch_sha256'])
