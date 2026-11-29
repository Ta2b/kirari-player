"""Vérifie une traduction sans retouche du rangement FP16 réellement utilisé par la fusion GMFSS."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"zml"))
from serie import essai_exclusif


def extraire(args):
    p=args.worktree/"src/gpu/cuda/backend/gmfss_native_net.cu"
    text=p.read_text()
    h=hashlib.sha256(text.encode()).hexdigest()
    if h!="754acd0aa531584167096bd1cf26f22c0b38af5cf17d21666502397f341057e7":
        raise ValueError(f"{p} : revalider la source du rangement")
    (args.out/"gmfss_native_net.cu").write_text(text)
    bits=text[text.index("__device__ __forceinline__ std::uint32_t pair_bits"):text.index("// x0 :")]
    kernel=text[text.index("constexpr int kPackPixels"):text.index("// Les entrées telles que")]
    driver="""extern "C" int lancer(const __half* a, const __half* b, long n, int count, __half* out, cudaStream_t stream) {
  const dim3 grid(static_cast<unsigned>((n + kPackPixels - 1) / kPackPixels),
                  static_cast<unsigned>(2 * count / kPackChannels));
  pack_features<false><<<grid, kPackThreads, 0, stream>>>(a, b, n, count, out);
  return static_cast<int>(cudaPeekAtLastError());
}
"""
    c="#include <cstdint>\n#include <cuda_fp16.h>\n#include <cuda_runtime.h>\n"+bits+kernel+driver
    (args.out/"cuda.cu").write_text(c)
    return {"source_sha":h,"lignes_reprises":len((bits+kernel).splitlines()),"lignes_total":len(c.splitlines())}


def compiler_amd(args,mode):
    root,rocm=args.out,args.rocm
    bundle=root/(mode+".bundle")
    hsaco=root/(mode+".hsaco")
    commands=[
        ["clang++","-std=c++20","-O3","-x","hip","--offload-arch=gfx1152","--offload-device-only",
         f"--rocm-path={rocm}","-nogpuinc","-I/usr/lib/clang/23","-I",rocm/"include","-include","cstdlib",
         "-include","hip/hip_runtime.h","-c",root/(mode+".cu"),"-o",bundle],
        ["clang-offload-bundler","-unbundle","-type=o","-targets=hipv4-amdgcn-amd-amdhsa--gfx1152",
         f"-input={bundle}",f"-output={hsaco}"],
        ["llvm-readelf","-h","-n",hsaco],
        ["llvm-objdump","-d","--mcpu=gfx1152",hsaco],
        ["llvm-objcopy","--dump-section",f".text={root/(mode+'.text')}",hsaco,os.devnull]]
    for name,cmd in zip(("compilation","extraction","elf","isa","texte"),commands):
        with (root/f"{mode}-amd-{name}.log").open("wb") as file:
            subprocess.run(cmd,check=True,stdout=file,stderr=subprocess.STDOUT)
    if "DYN" not in (root/f"{mode}-amd-elf.log").read_text() or "pack_features" not in (root/f"{mode}-amd-isa.log").read_text():
        raise ValueError(f"{mode} : objet de code gfx1152 inattendu")
    return {"hsaco_sha":hashlib.sha256(hsaco.read_bytes()).hexdigest(),"octets":hsaco.stat().st_size,
            "code_machine_sha":hashlib.sha256((root/(mode+".text")).read_bytes()).hexdigest(),
            "argv":[list(map(str,c)) for c in commands]}


def formats(args,report):
    out,rocm=args.out,args.rocm
    env=dict(os.environ,HIP_PLATFORM="nvidia",ROCM_PATH=str(rocm),HIP_PATH=str(rocm),CUDA_PATH="/opt/cuda",HIPCC_VERBOSE="7")
    def run(tag,argv):
        with (out/(tag+".log")).open("wb") as file:
            code=subprocess.run(argv, env=env,stdout=file,stderr=subprocess.STDOUT).returncode
        report.setdefault("commandes",{})[tag]={"code":code,"argv":list(map(str,argv))}
        return code
    for mode in ("cuda","perl","clang"):
        src=out/(mode+".cu")
        if mode=="perl":
            cmd=["perl",rocm/"libexec/hipify/hipify-perl","--print-stats",out/"cuda.cu","-o",src]
            assert run(mode+"-hipify",cmd)==0
        if mode=="clang":
            cmd=[rocm/"bin/hipify-clang",f"--cuda-path={args.cuda12}","--clang-resource-directory=/usr/lib/clang/23",
                 "--cuda-gpu-arch=sm_89","--print-stats","-o",src,out/"cuda.cu","--","-std=c++20","-idirafter","/opt/cuda/include"]
            assert run(mode+"-hipify",cmd)==0
        compiler="/opt/cuda/bin/nvcc" if mode=="cuda" else rocm/"bin/hipcc"
        assert run(mode+"-sm89",[compiler,"-std=c++20","-arch=sm_89","-O3","-shared","-Xcompiler=-fPIC",src,
                                 "-o",out/(mode+".so")])==0
        dump=subprocess.check_output(["/opt/cuda/bin/cuobjdump","--dump-sass",out/(mode+".so")],text=True)
        parts=re.split(r"^\s*Function : (\S+)\s*$",dump,flags=re.M)
        body,=[s for name,s in zip(parts[1::2],parts[2::2]) if "pack_features" in name]
        inst=re.findall(r"^\s*/\*[\da-f]+\*/\s+([^/]+?)\s*;\s*/\* 0x",body,re.M)
        sas="\n".join(" ".join(i.split()) for i in inst)+"\n"
        (out/(mode+".sass")).write_text(sas)
        info=report.setdefault("sm89",{})[mode]={"instructions":len(inst),"sass_sha":hashlib.sha256(sas.encode()).hexdigest()}
        words=re.findall(r"/\* 0x([\da-f]{16}) \*/",body[:body.find("..........")])
        assert len(words)==2*len(inst) and len(inst)>0
        info["machine_sha"]=hashlib.sha256(b"".join(int(w,16).to_bytes(8,"little") for w in words)).hexdigest()
        if mode=="cuda":
            continue
        report.setdefault("gfx1152",{})[mode]=compiler_amd(args,mode)


def mesurer(args,report):
    import torch
    # 64 vrais canaux par image, 527 pixels (31×17) pour exercer le bord incomplet des tuiles de 32.
    plane=31*17
    rng=np.random.default_rng(5794)
    a,b=[rng.standard_normal((64,plane)).astype("<f2") for _ in range(2)]
    expected=np.concatenate([a,b],axis=0).T.copy()
    x,z=[torch.from_numpy(v).cuda() for v in (a,b)]
    out=torch.empty((plane,128),dtype=torch.float16,device="cuda")
    for mode in ("cuda","perl","clang"):
        out.fill_(float("nan"))
        f=ctypes.CDLL(str(args.out/(mode+".so"))).lancer
        p=ctypes.c_void_p
        f.argtypes=[p,p,ctypes.c_long,ctypes.c_int,p,p]
        f.restype=ctypes.c_int
        assert f(x.data_ptr(),z.data_ptr(),plane,64,out.data_ptr(),torch.cuda.current_stream().cuda_stream)==0
        actual=out.cpu().numpy()
        differences=int(np.count_nonzero(expected.view("<u2")!=actual.view("<u2")))
        report["sm89"][mode].update(codes=actual.size,differents=differences,sortie_sha=hashlib.sha256(actual.tobytes()).hexdigest())
        assert differences==0


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("worktree","rocm","cuda12","out"): p.add_argument(key,type=lambda s:Path(s).resolve())
    p.add_argument("--amd-seul",action="store_true")
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    if args.amd_seul:
        report=json.loads((args.out/"rapport.json").read_text())
        report["gfx1152"]={mode:compiler_amd(args,mode) for mode in ("perl","clang")}
    else:
        report=extraire(args)
        formats(args,report)
        with essai_exclusif():
            mesurer(args,report)
    (args.out/"rapport.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
