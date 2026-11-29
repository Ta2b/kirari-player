"""Qualité contre le stencil direct puis mesure des deux tuiles dans des graphes de 8 lancements GPU."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np
from qualifier import differences, digest, essai_exclusif


def emit(exe, out, tag):
    out.mkdir(exist_ok=True, parents=True)
    stats = {"registres": exe.n_regs, "spills": exe.n_spills, "partage_octets": exe.metadata.shared}
    for ext in ("ttir", "ttgir", "ptx", "amdgcn", "cubin", "hsaco"):
        if ext not in exe.asm:
            continue
        data = exe.asm[ext]
        (out / f"{tag}.{ext}").write_bytes(data.encode() if isinstance(data, str) else data)
    if "cubin" in exe.asm:
        dump = subprocess.run(["/opt/cuda/bin/cuobjdump", "--dump-sass", out / f"{tag}.cubin"],
                              capture_output=True, text=True, check=True).stdout
        (out / f"{tag}.sass").write_text(dump)
        stats["mma"] = Counter(re.findall(r"\b(HMMA\.[\w.]+)\b", dump))
        if not stats["mma"]:
            raise ValueError(f"{tag} : aucune instruction matricielle dans le CUBIN")
    return stats


def measure(args, w, h, out, report, temp):
    import torch
    import triton
    from triton_c64 import convolution

    inp = np.memmap(args.fixture / "activations.f16", "<f2", "r").reshape(540, 960, 64)
    raw = (args.fixture / "poids.bin").read_bytes()
    if len(raw) != 73984:
        raise ValueError("filtre C64 et biais attendus")
    cpu = [np.ascontiguousarray(inp[:h, :w]).copy(), np.frombuffer(raw[:73728], "<f2").copy(),
           np.frombuffer(raw[73728:], "<f4").copy()]
    x, weights, bias = (torch.from_numpy(v).to("cuda") for v in cpu)
    y = torch.empty_like(x)
    combos = ((64, 4, 3), (32, 4, 2))
    names, graphs = [], []
    reference = args.references / f"cuda-direct-{w}x{h}.f16"
    refsha = digest(reference)
    if refsha not in (args.references / "SHA256SUMS").read_text().split():
        raise ValueError("empreinte natif absente")
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        stream.wait_stream(torch.cuda.default_stream())
        for bm, warps, stages in combos:
            name = f"m{bm}w{warps}s{stages}"
            def launch():
                return convolution[(triton.cdiv(w*h,bm),)](x, weights, bias, y, w, h, bm, stages,
                                                           num_warps=warps, num_stages=stages)
            y.fill_(float("nan"))
            exe = launch()
            stream.synchronize()
            code = emit(exe, out, name)
            result = temp / "sortie.f16"
            y.cpu().numpy().tofile(result)
            scores = differences(result, reference, w, h)
            if any(r["non_finis"] for r in scores.values()):
                raise ValueError("codes FP16 non finis")
            report["config"][name] = {"bloc_mnk": [bm,64,64], "warps": warps, "stages": stages,
                                      "executable": code, "qualite": scores, "sha_sortie": digest(result)}
            names.append(name)
            if w < 960:
                continue
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                for _ in range(8):
                    launch()
            graphs.append(graph)
        if graphs:
            for g in graphs:
                for _ in range(8):
                    g.replay()
            stream.synchronize()
            for index in (0,1,1,0):
                events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(24)]
                for start,end in events:
                    start.record(stream)
                    graphs[index].replay()
                    end.record(stream)
                stream.synchronize()
                times = [start.elapsed_time(end)*1000/8 for start,end in events]
                report["passes"].append({"variante":names[index],"échantillons_us":times,
                                          "médiane_us":float(np.median(times)), "p95_us":float(np.percentile(times,95))})
    report["tampons_résidents"] = sum(t.nbytes for t in (x, weights, bias, y))
    report["sha_oracle"] = refsha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fixture", "references", "resultats"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--temp", type=Path)
    args = parser.parse_args()
    args.resultats.mkdir(parents=True, exist_ok=True)
    with essai_exclusif(), tempfile.TemporaryDirectory(dir=args.temp) as td:
        temp = Path(td)
        os.environ["TRITON_CACHE_DIR"] = str(temp / "triton-cache")
        os.environ["CUDA_CACHE_PATH"] = str(temp / "cuda-cache")
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(temp / "torch-cache")
        import torch
        import triton
        source = Path(__file__).with_name("triton_c64.py")
        report = {"torch":torch.__version__, "triton":triton.__version__, "gpu":torch.cuda.get_device_name(),
                  "source_sha":digest(source), "lignes_noyau":len(source.read_text().splitlines()),
                  "activation_sha":digest(args.fixture/"activations.f16"), "poids_sha":digest(args.fixture/"poids.bin")}
        for w,h in ((31,17),(960,540)):
            case = f"{w}x{h}"
            part = report[case] = {"config":{},"passes":[]}
            measure(args,w,h,args.resultats/case,part,temp)
            (args.resultats/"rapport.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
            print(case, [(k,v["qualite"]) for k,v in part["config"].items()],
                  [(p["variante"],p["médiane_us"],p["p95_us"]) for p in part["passes"]], flush=True)


if __name__ == "__main__":
    main()
