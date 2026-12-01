#!/usr/bin/env python3
"""One CPU Slang compile: change only CoopMat accumulator element type/mul-add/zero."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
SRC=ROOT/'tools/bench/kernel_portable/slang_tuning/c64_winograd.slang'
explicit=sys.argv[1:]==['--explicit-narrow']
OUT=HERE/('acc32-explicit-narrow' if explicit else 'acc32-compile')

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    assert not OUT.exists()
    OUT.mkdir()
    code=SRC.read_text()
    candidate=code.replace('typealias C = CoopMat<half,','typealias C = CoopMat<float,')
    candidate=candidate.replace('coopMatMulAdd<half, false>','coopMatMulAdd<float, false>')
    candidate=candidate.replace('C(half(0))','C(float(0))')
    if explicit:
        candidate=candidate.replace('typealias C = CoopMat<float,',
            'typealias C16 = CoopMat<half, MemoryScope.Subgroup, CM, CN, CoopMatMatrixUse.MatrixAccumulator>;\n'
            'typealias C = CoopMat<float,')
        for acc in ('projection[line][m][n]','sums[p][m][n]','point[line][m][n]'):
            old=acc+'.Store<CoopMatMatrixLayout.RowMajor>('
            assert candidate.count(old)==1
            candidate=candidate.replace(old,'C16('+acc+').Store<CoopMatMatrixLayout.RowMajor>(')
    assert candidate!=code
    source=OUT/'c64_winograd_acc32.slang';source.write_text(candidate)
    slangc=ROOT/'build/rd-slang/usr/bin/slangc'
    env=os.environ.copy();env['LD_LIBRARY_PATH']=str(slangc.parent.parent/'lib')
    result={'scope':'CPU compile only; no GPU, no changed tuiling or weights/storage', 'explicit_narrow':explicit,'source_sha256':sha(SRC),
            'candidate_sha256':sha(source),'cases':{}}
    for name,relu,gate in [('relu',1,0),('fused_gate',0,1)]:
        spv=OUT/(name+'.spv')
        args=[str(slangc),str(source),'-entry','main','-target','spirv','-O3','-DCOLUMN_MAJOR=1',
              f'-DBODY_RELU={relu}',f'-DBODY_GATE={gate}','-DBODY_PROJECT=0','-o',str(spv)]
        c=subprocess.run(args,env=env,capture_output=True,text=True,timeout=45)
        row={'argv':args,'exit':c.returncode,'diagnostic':c.stderr}
        if c.returncode==0:
            val=subprocess.run(['spirv-val','--target-env','vulkan1.2',spv],capture_output=True,text=True,timeout=10)
            row.update({'spirv_val':val.returncode,'validation_diagnostic':val.stderr,'spv_sha256':sha(spv)})
        result['cases'][name]=row
    (OUT/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({name:{'exit':row['exit'],'spirv_val':row.get('spirv_val'),'diagnostic':row['diagnostic'][:650]} for name,row in result['cases'].items()},indent=2))
if __name__=='__main__':main()
