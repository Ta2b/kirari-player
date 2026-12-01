#!/usr/bin/env python3
"""Mechanical CPU staging of bounded workspace captures after the single pre-enqueue write failure."""
import json
import os
from pathlib import Path
import shutil

import mixed_motion_stage_build as b
import mixed_motion_cpu as cpu
import mixed_motion_compare as cmp
import mixed_wide_cpu as wide

REPORT=b.REPORT;WORKSPACE=wide.g.UP/'rife-motion-captures-v2';RECEIPT=REPORT/'capture-recovery-v2.json'
CAP=768*1024**2;H,W=1088,1920;SH=1080
EXPECTED={'input.f16':11*H*W*2,'flow.f16':4*H*W*2,'mask.f16':H*W*2,
          'tail-x.f16':4*H*W*2,'tail-y.f16':20*(H//2)*(W//2)*2,
          'warp1.f16':3*SH*W*2,'warp2.f16':3*(SH*2)*(W*2)*2,'ring1.rgba16':SH*W*8}


def main():
    assert not RECEIPT.exists() and not WORKSPACE.exists() and sum(EXPECTED.values())*4<CAP
    assert shutil.disk_usage(WORKSPACE.parent).free>CAP+512*1024**2
    build=json.loads(b.RESULT.read_text());assert wide.sha(build['binary'])==build['binary_sha256']
    case,fixture='425-1080','stress1080';old=b.DEST/case/fixture;log=REPORT/'gpu-425-1080-stress1080-v1.log';pre=REPORT/'gpu-425-1080-stress1080-pre-v1.json'
    failure=REPORT/'gpu-425-1080-stress1080-v1.json';assert not failure.exists()
    text=log.read_text();assert text.count('FAILED:')==1 and 'REQUIRE( out.write(' in text and '49 passed | 1 failed' in text
    assert {x.name for x in old.iterdir()}=={'input.f16'}
    partial=old/'input.f16';size=partial.stat().st_size;assert 0<size<EXPECTED['input.f16']
    _,f=cpu.contract(case,fixture)
    with Path(f['file']).open('rb') as src:assert src.read(size)==partial.read_bytes()  # exact prefix, not a mismatch in model bytes
    cache=b.DEST/case/'cache/vulkan';current=cmp.inventory(cache);assert current==json.loads(pre.read_text())['cache_before']
    source=(b.HERE/'mixed_motion_probe.inc').read_text();assert source.index('stage_save(dest/"input.f16",actual_input)')<source.index('backend->enqueue(*fused,inputs,outputs)')
    assert wide.sha(b.HERE/'mixed_motion_probe.inc')==build['probe_source_sha256']
    failed={'case':case,'fixture':fixture,'status':'stopped-preenqueue-write-failure','admitted_55db':None,
            'original_gpu_exit':42,'capture_log_sha256':wide.sha(log),'preflight_sha256':wide.sha(pre),'cache_sha_inode_mtime_unchanged':True,
            'partial_input_bytes':size,'expected_input_bytes':EXPECTED['input.f16'],'partial_input_sha256':wide.sha(partial),
            'partial_matches_expected_prefix':True,'reason':'stage_save input write failed before actual engine enqueue; errno not captured, global tmpfs free; no flow/mask or RGB result'}
    # Preserve every original directory (including the partial capture), then redirect only the output path.
    # The binary, caches, fixtures, and engine code stay untouched. This is authorized workspace storage.
    WORKSPACE.mkdir();links={}
    for c in ('425-1080','422lite-1080'):
        for s in ('stress1080','nia1080'):
            path=b.DEST/c/s;arch=path.with_name(s+('-preenqueue-exit42-v1' if (c,s)==(case,fixture) else '-empty-v1'))
            assert path.is_dir() and not path.is_symlink() and not arch.exists()
            if (c,s)!=(case,fixture):assert not list(path.iterdir())
            target=WORKSPACE/(c+'-'+s);target.mkdir()
            path.rename(arch);path.symlink_to(target,target_is_directory=True)
            assert path.resolve()==target.resolve() and not list(target.iterdir())
            links[c+'/'+s]={'link':str(path),'workspace_destination':str(target),'preserved_original_directory':str(arch)}
    preserved=Path(links[case+'/'+fixture]['preserved_original_directory'])/'input.f16'
    assert wide.sha(preserved)==failed['partial_input_sha256'];failed['preserved_partial_file']=str(preserved)
    failure.write_text(json.dumps(failed,indent=2)+'\n')
    rec={'scope':'mechanical workspace destination retry only; same binary, cache identities, shader, math, 90s; no GPU',
         'binary_sha256':build['binary_sha256'],'original_failure_sha256':wide.sha(failure),'original_gpu_log_sha256':wide.sha(log),
         'workspace':str(WORKSPACE),'bytes_per_capture':sum(EXPECTED.values()),'expected_capture_sizes':EXPECTED,'maximum_four_captures_bytes':sum(EXPECTED.values())*4,
         'workspace_cap_bytes':CAP,'links':links,'cache_before':current,'gpu_accessed':False}
    RECEIPT.write_text(json.dumps(rec,indent=2)+'\n');print(json.dumps({k:rec[k] for k in ('workspace','bytes_per_capture','maximum_four_captures_bytes','workspace_cap_bytes')}))


if __name__=='__main__':main()
