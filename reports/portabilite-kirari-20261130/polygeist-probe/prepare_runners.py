#!/usr/bin/env python3
"""CPU build of authenticated CUDA/GLSL/MLIR pool harnesses and oracle receipts."""

import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from probe import HERE, ROOT, sha

OUT=HERE/'runner-cpu-v1'

def run(cmd,name,timeout=90):
    cmd=list(map(str,cmd));env={**os.environ,'CUDA_VISIBLE_DEVICES':''}
    with (OUT/name).open('x') as log:
        log.write(shlex.join(cmd)+'\n');log.flush()
        subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=timeout,env=env)

def main():
    assert not OUT.exists();OUT.mkdir()
    subprocess.run([sys.executable,HERE/'fixture.py'],check=True,timeout=30)
    mlir_tiny=Path(json.loads((HERE/'serialize-cpu-v1/receipt.json').read_text())['spirv'][0]['path'])
    mlir_real=Path(json.loads((HERE/'large-cpu-v1/receipt.json').read_text())['shader'])
    tfix=ROOT/'reports/portabilite-kirari-20261130/slang-cubecl/tfix-glue'
    glsl=tfix/'tfix_pool.spv';src=tfix/'tfix_pool.comp';stock=tfix/'backend-private-reviewed/overlay/src/kernels/glsl/tfix_vk_pool.comp'
    assert sha(src)==sha(stock) and sha(glsl)=='feb07341d3569b2a6d3e6d5c3465f4ed7d79433440a58dd050b5f17864eefe89'
    for name,p in [('mlir-odd',mlir_tiny),('mlir-real',mlir_real),('glsl-real',glsl)]:
        run(['spirv-val','--target-env','vulkan1.2',p],name+'.val.log',10)
    vk=OUT/'pool-vk';cuda=OUT/'pool-cuda'
    run(['c++','-std=c++23','-O2','-Wall','-Wextra','-Werror','-Wno-missing-field-initializers','-I.','-I/home/ta2b/ajp-deps-main/include',HERE/'pool_vk.cpp','-lvulkan','-o',vk],'vulkan-compile.log')
    run(['/opt/cuda/bin/nvcc','-std=c++17','-O3','-arch=sm_89','-Xptxas=-v',HERE/'pool_cuda.cu','-o',cuda],'cuda-compile.log')
    rpt={'scope':'CPU compiler/link and independent oracle only, no GPU',
         'files':{str(p):sha(p) for p in (HERE/'pool_cuda.cu',HERE/'pool_vk.cpp',HERE/'cpu-v1/pool.cu',HERE/'fixtures/receipt.json',
           mlir_tiny,mlir_real,glsl,src,stock,vk,cuda)},
         'shaders':{'mlir-odd':str(mlir_tiny),'mlir-real':str(mlir_real),'glsl-real':str(glsl)},
         'bins':{'vk':str(vk),'cuda':str(cuda)},'owner_gpu_authorization_required':True,
         'quality':'odd CUDA then MLIR, real CUDA then GLSL then MLIR; all codes exact twice; odd padding protected; stop first red',
         'service':'real only if quality all green; GLSL/MLIR/MLIR/GLSL ABBA 1s warmup, 32 service and 32 GPU samples separate'}
    (OUT/'receipt.json').write_text(json.dumps(rpt,indent=2)+'\n');print('PASS CPU',sha(OUT/'receipt.json'))

if __name__=='__main__':main()
