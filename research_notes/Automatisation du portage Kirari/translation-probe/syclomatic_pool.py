"""CPU only, actual RC11 TemporalFix CUDA pool extraction and SYCLomatic migration."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

here=Path(__file__).resolve().parent
root=here.parents[2]
base=root/'build/chantier-nvidia/upgrade-11.5-20261130/rc115-stack-only-candidate'
work=root/'build/chantier-nvidia/portable-syclomatic-pool-20261130'
archive_sha='cc55bef43a9cf254ab2127bbaa4b307bddb4fec70a8877e48694c5f6d38f431d'


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--cuda-headers',type=Path,default=Path('/opt/cuda/include'));a.add_argument('--label',default='cuda135');v=a.parse_args()
    assert re.fullmatch(r'[a-z0-9-]+',v.label) and sha(work/'linux_release.tgz')==archive_sha
    tool=work/'tool/bin/c2s';version=subprocess.check_output([str(tool),'--version'],text=True)
    assert '1bf0129453c284110ac35fe59e3f9a38c1e3d110' in version
    source=base/'src/gpu/cuda/backend/tfix_fused_kernels.cu';spec=base/'src/kernels/spec/tfix_fused.h';text=source.read_text()
    m=re.search(r'^__global__ void pool_kernel\(.*?^}',text,flags=re.M|re.S);assert m and re.search(r'kTfixImage\s*=\s*3\s*;',spec.read_text())
    run=work/v.label;run.mkdir();src=run/'input';src.mkdir();p=src/'pool.cu'
    # Kernel identique, seul constexpr résolu. Driver host minimal : mêmes dimensions et stream,
    # pointer image déjà décalé par l'appelant, pas de réécriture algorithme ni d'alias.
    kernel=m[0].replace('kernels::kTfixImage','3')
    translation_unit='#include <cuda_runtime.h>\n#include <cuda_fp16.h>\n'+kernel+'''\n
cudaError_t launch_pool(const __half* rgb, __half* image, int height, int width, cudaStream_t stream) {
  pool_kernel<<<dim3((width + 15) / 16, (height + 15) / 16, 1), dim3(16, 16), 0, stream>>>(rgb, image, height, width);
  return cudaGetLastError();
}
'''
    with p.open('x') as f:f.write(translation_unit)
    args=[str(tool),'--in-root='+str(src),'--out-root='+str(run/'translated'),'--cuda-include-path='+str(v.cuda_headers),str(p),'--','-std=c++17','-nocudalib','-idirafter','/opt/cuda/include']
    with (run/'migration.log').open('x') as f:
        result=subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,timeout=60)
    rows={str(q.relative_to(run)):sha(q) for q in (run/'translated').rglob('*') if q.is_file()}
    dp=run/'translated/pool.dp.cpp';generated=dp.is_file();diagnostics=(run/'migration.log').read_text(errors='replace')
    compile_result=None
    if generated:
        # Épreuve de présence du vrai frontend SYCL/headers, ne pas maquiller avec un shim half.
        cmd=['clang++','-std=c++17','-fsycl','-I'+str(work/'tool/include'),'-fsyntax-only',str(dp)]
        with (run/'compile.log').open('x') as f: r=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,timeout=45)
        compile_result={'argv':cmd,'exit':r.returncode,'log_sha256':sha(run/'compile.log')}
    receipt={'gpu':False,'scope':'pure source translator; no claims about SYCL/Vulkan execution','version':version.strip(),'archive_sha256':archive_sha,'tool_sha256':sha(tool),
             'source':str(source),'source_sha256':sha(source),'spec_sha256':sha(spec),'source_lines':[text[:m.start()].count('\n')+1,text[:m.end()].count('\n')+1],
             'input':str(p),'input_sha256':sha(p),'kernel_adaptation':'resolve constexpr kTfixImage=3 only; host shim pointer already offset, identical 16x16 launch',
             'headers':str(v.cuda_headers),'argv':args,'migration_exit':result.returncode,'migration_log_sha256':sha(run/'migration.log'),
             'generated':generated,'outputs':rows,'diagnostics_tail':diagnostics[-3500:],'syntax_compile':compile_result}
    with (run/'receipt.json').open('x') as f:json.dump(receipt,f,indent=2);f.write('\n')
    print(json.dumps({k:receipt[k] for k in ('migration_exit','generated','syntax_compile','diagnostics_tail')},ensure_ascii=False))


if __name__=='__main__':main()
