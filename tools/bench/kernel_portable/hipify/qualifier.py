"""Rejoue le C64 d'origine et ses deux traductions HIP sur les mêmes tampons et la même RTX."""
import argparse
import ctypes
import difflib
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qualifier import differences, digest, essai_exclusif


def asm(lib, output=None, symbol="11conv_kernel"):
    dump=subprocess.check_output(["/opt/cuda/bin/cuobjdump","--dump-sass",lib],text=True)
    parts=re.split(r"^\s*Function : (\S+)\s*$",dump,flags=re.M)
    only,=[(name,section) for name,section in zip(parts[1::2],parts[2::2]) if symbol in name]
    name,section=only
    inst=re.findall(r"^\s*/\*[\da-f]+\*/\s+([^/]+?)\s*;\s*/\* 0x",section,re.M)
    if not inst or not any("HMMA.16816.F16" in i for i in inst):
        raise ValueError(f"{lib} : noyau FP16 introuvable")
    instructions="\n".join(" ".join(i.split()) for i in inst)+"\n"
    (output if output else lib.with_suffix(".sass")).write_text(instructions)
    # Deux mots de 64 bits par instruction. Ils incluent contrôle d'ordonnancement et réutilisation.
    words=re.findall(r"/\* 0x([\da-f]{16}) \*/",section[:section.find("..........")])
    if len(words) != 2*len(inst):
        raise ValueError(f"{len(words)} mots pour {len(inst)} instructions")
    machine=b"".join(int(w,16).to_bytes(8,"little") for w in words)
    return {"symbole":name,"instructions":len(inst),"hmma_f16":instructions.count("HMMA.16816.F16"),
            "sha_sass":hashlib.sha256(instructions.encode()).hexdigest(),"sha_machine":hashlib.sha256(machine).hexdigest(),
            "sha_so":digest(lib)}


def bench(args):
    import torch
    methods={}
    report={"gpu":torch.cuda.get_device_name(),"modules":{},"formes":{},"passes":[]}
    if args.direct:
        modules = {"direct": args.direct / "cuda.so"}
    else:
        modules = {}
    modules.update((mode, args.out / (mode + ".so")) for mode in ("cuda", "perl-fp8", "clang-fp8"))
    for mode, lib in modules.items():
        dll=ctypes.CDLL(str(lib))
        p=ctypes.c_void_p
        dll.poids.argtypes=[p,p]
        dll.poids.restype=ctypes.c_size_t
        dll.lancer.argtypes=[p,p,p,p,ctypes.c_int,ctypes.c_int,p]
        dll.lancer.restype=ctypes.c_int
        methods[mode]=dll
        symbol = "8vertical11convolution" if args.direct and mode != "direct" else "11conv_kernel"
        assembly = args.out / (mode + ".sass")
        report["modules"][mode] = asm(lib, assembly, symbol)
        if mode in ("perl-fp8", "clang-fp8"):
            native=(args.out/"cuda.sass").read_text().splitlines(True)
            current=assembly.read_text().splitlines(True)
            (args.out/(mode+".sass.diff")).write_text("".join(difflib.unified_diff(native,current)))
    raw=(args.fixture/"poids.bin").read_bytes()
    krsc=np.frombuffer(raw[:73728],dtype=np.uint16)
    all_packed={}
    for mode,dll in methods.items():
        size=dll.poids(krsc.ctypes.data,None)
        data=np.empty(size,dtype=np.uint8)
        dll.poids(krsc.ctypes.data,data.ctypes.data)
        all_packed[mode]=data
    if any(not np.array_equal(data, all_packed["cuda"]) for mode, data in all_packed.items() if mode != "direct"):
        raise ValueError("poids rangés différents")
    weights = {mode: torch.from_numpy(data).cuda() for mode, data in all_packed.items()}
    bias=torch.from_numpy(np.frombuffer(raw[73728:],"<f4").copy()).cuda()
    full=np.memmap(args.fixture/"activations.f16","<f2","r").reshape(540,960,64)
    report["sha_activation"]=digest(args.fixture/"activations.f16")
    report["sha_poids"]=digest(args.fixture/"poids.bin")
    stream=torch.cuda.Stream()
    with tempfile.TemporaryDirectory(dir=args.temp) as td, torch.cuda.stream(stream):
        stream.wait_stream(torch.cuda.default_stream())
        for w,h in ((31,17),(960,540)):
            x=torch.from_numpy(np.ascontiguousarray(full[:h,:w]).copy()).cuda()
            y=torch.empty_like(x)
            golden=args.references/f"cuda-direct-{w}x{h}.f16"
            report["formes"][f"{w}x{h}"]={}
            graphs={}
            cuda_wino = Path(td) / "cuda-winograd.f16"
            for mode,dll in methods.items():
                def launch():
                    status=dll.lancer(x.data_ptr(),weights[mode].data_ptr(),bias.data_ptr(),y.data_ptr(),w,h,stream.cuda_stream)
                    if status: raise RuntimeError(f"{mode} : statut runtime {status}")
                y.fill_(float("nan"))
                launch()
                stream.synchronize()
                out=Path(td)/"sortie.f16"
                y.cpu().numpy().tofile(out)
                stats=differences(out,golden,w,h)
                report["formes"][f"{w}x{h}"][mode]={"sha":digest(out),"oracle":digest(golden),"qualite":stats}
                if any(v["non_finis"] for v in stats.values()):
                    raise ValueError(f"{mode} : sortie non finie")
                if not args.direct or mode == "direct":
                    if any(v["codes_differents"] for v in stats.values()):
                        raise ValueError(f"{mode} : oracle direct différent")
                elif mode == "cuda":
                    out.replace(cuda_wino)
                elif digest(out) != digest(cuda_wino):
                    raise ValueError(f"{mode} : oracle Winograd différent")
                if w==960:
                    graph=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph,stream=stream):
                        for _ in range(12): launch()
                    graphs[mode]=graph
            if graphs:
                for graph in graphs.values():
                    for _ in range(8): graph.replay()
                stream.synchronize()
                for mutant in ("perl-fp8","clang-fp8"):
                    reference = "direct" if args.direct else "cuda"
                    order = (reference, "cuda", mutant, mutant, "cuda", reference) if args.direct else ("cuda", mutant, mutant, "cuda")
                    for mode in order:
                        pairs=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(24)]
                        for a,b in pairs:
                            a.record(stream)
                            graphs[mode].replay()
                            b.record(stream)
                        stream.synchronize()
                        vals=[a.elapsed_time(b)*1000/12 for a,b in pairs]
                        report["passes"].append({"comparatif":mutant,"voie":mode,"mediane_us":float(np.median(vals)),
                                                 "p95_us":float(np.percentile(vals,95)),"mesures_us":vals})
    (args.out/"rapport.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("out","fixture","references","temp"):
        p.add_argument(key,type=lambda s:Path(s).resolve())
    p.add_argument("--direct", type=lambda s: Path(s).resolve(), help="Dossier du témoin direct, pour mesurer les trois Winograd")
    with essai_exclusif():
        bench(p.parse_args())
