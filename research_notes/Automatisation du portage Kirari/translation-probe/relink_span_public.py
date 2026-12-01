#!/usr/bin/env python3
"""Relink exact public shader catalogue for calibration; CPU verify_artifact, no Vulkan API."""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PRIOR=HERE/'span-preflight';OUT=HERE/'span-preflight-public'
PUBLIC=ROOT/'reports/portabilite-kirari-20261130/slang-cubecl/span-qualification/mix-public-cpu-v3'
BUILD=ROOT/'build/chantier-nvidia/upgrade-11.5-20261130/build'
ARCHIVE='src/gpu/vulkan/backend/libkirari_vk_backend.a'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run(cmd,log):
    with log.open('x') as f:
        print(shlex.join(map(str,cmd)),file=f,flush=True)
        subprocess.run(cmd,cwd=BUILD,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=120)

def main():
    assert not OUT.exists();OUT.mkdir()
    a=json.loads((PRIOR/'receipt.json').read_text());b=json.loads((PUBLIC/'mix-public-prepare-v1.json').read_text())
    assert a['artifact_sha256']==b['artifact_sha256']==sha(a['artifact'])
    archive=PUBLIC/'libkirari_vk_backend.a';assert sha(archive)==b['private_shader_archive_sha256']
    required={'net_conv','net_conv_f16','net_conv_coopmat_f16','net_depth_space','net_depth_space_f16'}
    rows={x['name']:x for x in b['public_shader_table']}
    for key in sorted(required):
        p=PUBLIC/'spv'/(key+'.spv');row=rows[key]
        assert sha(p)==row['public_sha256'] and row['spirv_val_exit']==0
        run(['spirv-val','--target-env','vulkan1.2',p],OUT/(key+'.val.log'))
    cmd=shlex.split((PRIOR/'compile.log').read_text().splitlines()[0]);obj=OUT/'gate.o'
    cmd[cmd.index('-o')+1]=str(obj);run(cmd,OUT/'compile.log')
    cmd=shlex.split((PRIOR/'link.log').read_text().splitlines()[0]);binary=OUT/'gate-export'
    cmd[cmd.index(str(PRIOR/'gate.o'))]=str(obj);cmd[cmd.index(ARCHIVE)]=str(archive);cmd[cmd.index('-o')+1]=str(binary)
    run(cmd,OUT/'link.log')
    # Authenticate every embedded shader, not just the two hashes in the cache.
    sys.path.insert(0,str(PUBLIC.parent));from public_mix_prepare import embedded_table
    linked=embedded_table(binary,list(rows)); assert all(hashlib.sha256(linked[k]).hexdigest()==r['public_sha256'] for k,r in rows.items())
    run([binary,'--verify-artifact-cpu',a['artifact']],OUT/'verify-artifact.log')
    log=(OUT/'verify-artifact.log').read_text();assert log.count('PASS verify_artifact CPU align=')==6
    a.update({'scope':'CPU compile/relink exact public shader archive and verify_artifact; no Vulkan API/GPU',
              'gate_binary_sha256':sha(binary),'gate_binary':str(binary),'slang_binary':str(PRIOR/'slang-quality'),
              'public_shader_archive':str(archive),'public_shader_archive_sha256':sha(archive),
              'embedded_public_shaders':len(rows),'required_span_gate_shaders':sorted(required),
              'cpu_verify_artifact_log_sha256':sha(OUT/'verify-artifact.log'),'cpu_verify_artifact_passed':True,
              'prior_refused_gpu_run':'gpu-span-historical-gate-20261130/gate-export.log'})
    (OUT/'receipt.json').write_text(json.dumps(a,indent=2)+'\n');print('PASS public catalogue and synthetic verify_artifact CPU',sha(binary))

if __name__=='__main__':main()
