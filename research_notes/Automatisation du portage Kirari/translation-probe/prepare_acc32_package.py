#!/usr/bin/env python3
"""One fixed candidate: replace two proven historical SPIR-V modules, same plan/data."""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
STOCK=ROOT/'build/lecteur-zml/slang-winograd-portes/paquet-sans-res'
SRC=HERE/'acc32-explicit-narrow'
OUT=HERE/'acc32-package'
HISTORY='bdb50f8a525f65107686c6db3075714a5f8b0f8b93d67faf4b68c82bdd3d25cf'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    assert not OUT.exists() and not (HERE/'acc32-package-receipt.json').exists()
    proof=json.loads((SRC/'result.json').read_text());assert proof['explicit_narrow']
    assert sha(STOCK/'SHA256SUMS')==HISTORY
    subprocess.run(['sha256sum','-c','SHA256SUMS','--quiet'],cwd=STOCK,check=True,timeout=10)
    assert sha(SRC/'stock-repro-relu.spv')==sha(STOCK/'relu.spv')
    assert sha(SRC/'stock-repro-gate.spv')==sha(STOCK/'fused_gate.spv')
    shutil.copytree(STOCK,OUT)
    changes={}
    for name in ('relu','fused_gate'):
        filename=name+'.spv';row=proof['cases'][name]
        assert row['exit']==0 and row['spirv_val']==0 and sha(SRC/filename)==row['spv_sha256']
        dis=subprocess.check_output(['spirv-dis',SRC/filename],text=True,timeout=10)
        assert 'OpTypeCooperativeMatrixKHR %float' in dis and 'OpCooperativeMatrixMulAddKHR' in dis and 'OpFConvert' in dis
        assert 'SPV_NV_cooperative_matrix' not in dis
        changes[filename]={'old_sha256':sha(STOCK/filename),'new_sha256':sha(SRC/filename)}
        shutil.copy2(SRC/filename,OUT/filename)
    lines=(STOCK/'SHA256SUMS').read_text().splitlines();result=[]
    for l in lines:
        old,name=l.split('  ',1)
        if name in changes:
            assert old==changes[name]['old_sha256'];old=changes[name]['new_sha256']
        else: assert sha(OUT/name)==old
        result.append(f'{old}  {name}')
    (OUT/'SHA256SUMS').write_text('\n'.join(result)+'\n')
    subprocess.run(['sha256sum','-c','SHA256SUMS','--quiet'],cwd=OUT,check=True,timeout=10)
    for shader in sorted(OUT.glob('*.spv')):
        subprocess.run(['spirv-val','--target-env','vulkan1.2',shader],check=True,timeout=10)
    assert sha(OUT/'plan.tsv')==sha(STOCK/'plan.tsv') and len(changes)==2
    receipt={'scope':'CPU preparation only; FP32 fragment accumulator then explicit FP16 phase storage, no GPU',
             'historical_package_sha256':HISTORY,'package_sha256':sha(OUT/'SHA256SUMS'),
             'unchanged_plan_sha256':sha(OUT/'plan.tsv'),'changed_shaders':changes,
             'validated_shader_count':6,'unchanged_asset_count':len(lines)-2,
             'guard_db':75.5711,'owner_gpu_authorization_required':True}
    (HERE/'acc32-package-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt,indent=2))

if __name__=='__main__':main()
