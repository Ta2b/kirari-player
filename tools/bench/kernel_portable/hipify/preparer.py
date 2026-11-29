"""Fige la véritable convolution directe, avec sa fermeture d'inclusions et les sorties des deux HIPIFY."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess


def procedure(cmd, log, **kwargs):
    with log.open("wb") as stream:
        return subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, **kwargs).returncode


def copie(src, root, rel, paths):
    if rel in paths:
        return
    content = (src/rel).read_bytes()
    paths[rel] = hashlib.sha256(content).hexdigest()
    dst = root/rel
    dst.parent.mkdir(exist_ok=True, parents=True)
    dst.write_bytes(content)
    for sub in re.findall(rb'^#include "(gpu/[^"]+)"', content, re.M):
        copie(src, root, sub.decode(), paths)


def main(args):
    orig = args.out/"cuda"
    orig.mkdir(parents=True,exist_ok=True)
    files = {}
    header = "span_native_wino_vertical.cuh" if args.winograd else "span_native_conv.cuh"
    harness = "winograd.cu" if args.winograd else "direct.cu"
    copie(args.worktree/"src", orig, f"gpu/cuda/backend/{header}", files)
    shutil.copyfile(Path(__file__).with_name(harness), orig / "direct.cu")
    files["direct.cu"] = hashlib.sha256((orig/"direct.cu").read_bytes()).hexdigest()
    conversions={}
    for mode in ("perl","clang"):
        dest=args.out/mode
        dest.mkdir(exist_ok=True)
        for name in files:
            target=dest/name
            target.parent.mkdir(parents=True, exist_ok=True)
            log=dest/(Path(name).name+".log")
            if mode=="perl":
                cmd=["perl",args.rocm/"libexec/hipify/hipify-perl","--print-stats",orig/name,"-o",target]
            else:
                cmd=[args.rocm/"bin/hipify-clang",f"--cuda-path={args.cuda12}",f"--clang-resource-directory={args.clang_resources}","--cuda-gpu-arch=sm_89",
                     "--print-stats","-o",target,orig/name,"--","-x","cuda","-std=c++20","-I",orig,
                     "-idirafter","/opt/cuda/include"]
            status=procedure(cmd,log)
            conversions[f"{mode}/{name}"]={"argv":list(map(str,cmd)),"code":status,"produit":target.is_file()}
    (args.out/"conversion.json").write_text(json.dumps({"fichiers":files,"conversions":conversions},
                                                       indent=2,ensure_ascii=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("worktree","rocm","cuda12","out"):
        p.add_argument(key,type=lambda s:Path(s).resolve())
    p.add_argument("--clang-resources",type=Path,default=Path("/usr/lib/clang/23"))
    p.add_argument("--winograd", action="store_true")
    main(p.parse_args())
