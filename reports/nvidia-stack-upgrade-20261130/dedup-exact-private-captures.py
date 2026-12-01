#!/usr/bin/env python3
"""Share Btrfs extents between exact historical captures; preserve paths and bytes."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]/'build/chantier-nvidia/upgrade-11.5-20261130'
OUT=HERE/'dedup-exact-private-captures-v1.json'
GROUPS=[
 ('f9f88b40e61bc48873fffcc3ce2c1d4229eafb9a7862e2b63f91cf55218d467b',['rife-motion-b2-span-v1/captures/span-fixed.f16','span-full-acc32-retune4x8-local-v1/captures/span-fixed.f16']),
 ('cb21e2305debeb2a8599f57b59cd9cb7b336de5e5b8d5e65d5d83e2dff919db1',['rife-motion-b2-span-v1/captures/span-C.f16','span-full-acc32-retune4x8-local-v1/captures/span-C.f16']),
 ('63d889d60fa99544135390e236e49036f1c2aae88f1874d1343c60729470dd12',['rife-motion-b2-span-v1/captures/span-A.f16','span-full-acc32-retune4x8-local-v1/captures/span-A.f16']),
 ('2db3f9fb963c372c26976599e0da4b8d99f9283af4156cb26516422c3e87def3',['rife-motion-b2-span-v1/captures/warp-span.f16','span-full-acc32-retune4x8-local-v1/captures/warp-span.f16']),
 ('c084500234562322487ead3d84810971606fc297d958b007d527bc0ae251e008',['rife-motion-captures-v2/425-1080-stress1080/input.f16','rife-wide-reader-ab-v1/stock-stage/425-1080/stress1080/input.f16','rife-wide-reader-ab-v1/stock-stage/422lite-1080/stress1080/input.f16','rife-motion-b2-stage-v1/425-1080/stress1080/input.f16','portable-combined-qualification-v1/fixtures/stress1080.f16','portable-combined-qualification-v2/fixtures/stress1080.f16','portable-combined-qualification-v2/425-1080/stress1080/input.f16','portable-combined-qualification-v2/422lite-1080/stress1080/input.f16']),
 ('31d9093da3c9696c53942f65540cea85e937ea83070bba6bb087874a48607cc7',['rife-wide-reader-ab-v1/stock-stage/425-1080/nia1080/input.f16','rife-wide-reader-ab-v1/stock-stage/422lite-1080/nia1080/input.f16','rife-motion-b2-stage-v1/425-1080/nia1080/input.f16','portable-combined-qualification-v1/fixtures/nia1080.f16','portable-combined-qualification-v2/fixtures/nia1080.f16','portable-combined-qualification-v2/425-1080/nia1080/input.f16','portable-combined-qualification-v2/422lite-1080/nia1080/input.f16']),
 ('5319c5a4fa603cd501927bb6001fa64460eab83705c923c14afec98cf7bfc1bc',['tfix-level-oracles-v1/s2/first002.output.ref.f32','tfix-level-oracles-v1/s3/first002.output.ref.f32']),
]
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ensure(ok,why):
    if not ok:raise RuntimeError(why)

def main():
    ensure(not OUT.exists(),'fresh receipt')
    for digest,paths in GROUPS:
        for name in paths:
            path=ROOT/name;ensure(path.is_file() and not path.is_symlink() and path.resolve()==path and sha(path)==digest,'preflight '+name)
    free=shutil.disk_usage(ROOT).free;rows=[]
    for digest,paths in GROUPS:
        source=ROOT/paths[0]
        for name in paths[1:]:
            target=ROOT/name;old=target.stat()
            ensure(sha(source)==sha(target)==digest,'unchanged before '+name)
            with tempfile.TemporaryDirectory(prefix='.capture-reflink-',dir=target.parent) as tmp:
                replacement=Path(tmp)/'copy'
                subprocess.run(['cp','--reflink=always','--preserve=mode,timestamps',str(source),str(replacement)],check=True)
                shutil.copystat(target,replacement)
                ensure(sha(replacement)==digest and replacement.stat().st_size==old.st_size,'identical new bytes')
                ensure(target.stat().st_ino==old.st_ino and target.stat().st_mtime_ns==old.st_mtime_ns,'no concurrent change')
                os.replace(replacement,target)
            ensure(sha(target)==digest and target.stat().st_mtime_ns==old.st_mtime_ns,'same content and mtime after')
            rows.append({'source':str(source),'target':str(target),'sha256':digest,'bytes':old.st_size,'mtime_ns':old.st_mtime_ns})
    after=shutil.disk_usage(ROOT).free
    result={'scope':'only allowlisted completed raw historical captures, no logical data deleted, reflink COW not hardlink; all paths SHA and mtime preserved','before_free':free,'after_free':after,'logical_duplicate_bytes':sum(r['bytes'] for r in rows),'rows':rows}
    OUT.write_text(json.dumps(result,indent=2)+'\n');print('exact duplicate captures',len(rows),'bytes',result['logical_duplicate_bytes'],'disk free',after)

if __name__=='__main__':main()
