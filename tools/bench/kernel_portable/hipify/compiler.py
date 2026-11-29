"""Compile les arbres obtenus pour sm_89 et gfx1152, et distingue la conversion brute de la réparation FP8."""
import argparse
import difflib
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess


def corriger_fp8(source, dest, temoin):
    shutil.copytree(source, dest, dirs_exist_ok=True)
    header = Path("gpu/cuda/backend/span_native16_kernels.cuh")
    data = (source/header).read_text()
    before = next(line for line in data.splitlines() if "__hip_cvt_float2_to_fp8x2(" in line)
    after = next(line for line in (temoin/header).read_text().splitlines() if "__nv_cvt_float2_to_fp8x2(" in line)
    for old,new in (("#include <hip/hip_fp8.h>", "#include <cuda_fp8.h>"), (before,after)):
        if data.count(old) != 1:
            raise ValueError(f"{old} absent ou ambigu")
        data=data.replace(old, "#if defined(__HIP_PLATFORM_NVIDIA__)\n"+new+"\n#else\n"+old+"\n#endif")
    (dest/header).write_text(data)
    (dest/"fp8.diff").write_text("".join(difflib.unified_diff((source/header).read_text().splitlines(True),
                                                              data.splitlines(True),str(source/header),str(dest/header))))


def process(args):
    out,rocm=args.out,args.rocm
    (out/"tmp").mkdir(exist_ok=True)
    env=dict(os.environ,TMPDIR=str(out/"tmp"),HIP_PLATFORM="nvidia",HIP_PATH=str(rocm),ROCM_PATH=str(rocm),
             CUDA_PATH="/opt/cuda",HIPCC_VERBOSE="7")
    report={}
    def run(tag, cmd):
        with (out/(tag+".log")).open("wb") as file:
            code=subprocess.run(cmd,env=env,stdout=file,stderr=subprocess.STDOUT).returncode
        report[tag]={"code":code,"argv":list(map(str,cmd))}
        return code
    def amd(mode,root):
        hipclang=["clang++","-std=c++20","-O3","-x","hip","--offload-arch=gfx1152","--offload-device-only",
                  f"--rocm-path={rocm}","-nogpulib","-I",args.clang_resources,"-I",rocm/"include",
                  "-I",root,"-ferror-limit=0","-c",root/"direct.cu","-o",out/(mode+"-gfx1152.o")]
        run(mode+"-gfx1152-complet",hipclang)
    if args.amd_seul:
        for mode in ("perl","clang"):
            amd(mode,out/mode)
        (out/"compilation-amd.json").write_text(json.dumps(report,indent=2)+"\n")
        return
    for mode in ("cuda","perl","clang"):
        root=out/mode
        compiler="/opt/cuda/bin/nvcc" if mode=="cuda" else rocm/"bin/hipcc"
        def nv(dir,label):
            return run(label+"-build",[compiler,"-arch=sm_89","-std=c++20","-O3","-shared","-Xcompiler=-fPIC",
                                       "-I",dir,dir/"direct.cu","-o",out/(label+".so")])
        code = nv(root,mode)
        if mode != "cuda":
            amd(mode,root)
            if code:
                status=(out/(mode+"-build.log")).read_text()
                if 'identifier "__hip_cvt_float2_to_fp8x2" is undefined' not in status:
                    raise ValueError(f"échec NVIDIA inattendu : {mode}")
                fixed=out/(mode+"-fp8")
                corriger_fp8(root,fixed,out/"cuda")
                code=nv(fixed,mode+"-fp8")
        if code:
            raise RuntimeError(f"compilation {mode} échouée")
    (out/"compilation.json").write_text(json.dumps(report,indent=2)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("out","rocm"): p.add_argument(key,type=lambda s:Path(s).resolve())
    p.add_argument("--clang-resources",type=Path,default=Path("/usr/lib/clang/23"))
    p.add_argument("--amd-seul",action="store_true")
    process(p.parse_args())
