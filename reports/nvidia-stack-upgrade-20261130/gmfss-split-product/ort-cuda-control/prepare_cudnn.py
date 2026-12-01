"""CPU only, authenticate installed CUDA13 cuDNN wheel and prepare one private loader alias."""
import base64
import ctypes
import hashlib
from importlib.metadata import distribution
import json
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    dist=distribution('nvidia-cudnn-cu13');assert dist.version=='9.24.0.43'
    files={}
    for r in dist.files:
        if not str(r).startswith('nvidia/cudnn/lib/libcudnn') or not str(r).endswith('.so.9'):continue
        path=Path(dist.locate_file(r)).resolve();h=sha(path);digest=base64.urlsafe_b64encode(bytes.fromhex(h)).decode().rstrip('=')
        assert r.hash.mode=='sha256' and r.hash.value==digest and int(r.size)==path.stat().st_size
        files[path.name]={'path':str(path),'sha256':h,'bytes':path.stat().st_size,'wheel_record_hash_verified':True}
    assert len(files)==10 and 'libcudnn.so.9' in files
    hdr=Path(dist.locate_file('nvidia/cudnn/include/cudnn_version.h'));text=hdr.read_text();assert all(f'#define CUDNN_{k} {v}' in text for k,v in (('MAJOR',9),('MINOR',24),('PATCHLEVEL',0)))
    vendor=Path(files['libcudnn.so.9']['path']).parent;runtime=HERE/'runtime-cudnn-v1';runtime.mkdir()
    # The ORT CUDA EP calls dlopen("libcudnn.so"), whereas the wheel has only SONAME .9.
    alias=runtime/'libcudnn.so';alias.symlink_to(files['libcudnn.so.9']['path'])
    ld=str(runtime)+':'+str(vendor)+':/opt/cuda/lib64';env={**os.environ,'LD_LIBRARY_PATH':ld,'CUDA_VISIBLE_DEVICES':''}
    deps={}
    for name,row in files.items():
        text=subprocess.check_output(['ldd',row['path']],text=True,stderr=subprocess.STDOUT,env=env,timeout=10)
        assert 'not found' not in text and 'libcudart.so.12' not in text and 'libcublas.so.12' not in text
        deps[name]=text
    # Pure version API, not cudnnCreate/cudaGetDevice/etc. Visibility disabled to ensure no GPU context.
    code='import ctypes,json;c=ctypes.CDLL("libcudnn.so");c.cudnnGetVersion.restype=ctypes.c_size_t;c.cudnnGetCudartVersion.restype=ctypes.c_size_t;print(json.dumps({"cudnn_version":c.cudnnGetVersion(),"build_cuda_version":c.cudnnGetCudartVersion(),"maps":[x.split()[-1] for x in open("/proc/self/maps") if "libcudnn.so.9" in x]}))'
    version=json.loads(subprocess.check_output([sys.executable,'-B','-c',code],text=True,env=env,timeout=10))
    assert version['cudnn_version']==92400 and version['build_cuda_version']//1000==13 and version['maps'] and all(Path(x).resolve()==alias.resolve() for x in version['maps'])
    out={'gpu':False,'scope':'existing official local CUDA13 cuDNN wheel; no install or binary copy, one private alias',
         'package':'nvidia-cudnn-cu13==9.24.0.43','files':files,'header_sha256':sha(hdr),'alias':str(alias),'ld_library_path':ld,
         'version_api':version,'ldd':deps}
    with (HERE/'cudnn-preflight.json').open('x') as f:json.dump(out,f,indent=2);f.write('\n')
    print('CPU PASS cuDNN wheel RECORD exact, CUDA13, version API, private soname alias, no GPU')


if __name__=='__main__':main()
