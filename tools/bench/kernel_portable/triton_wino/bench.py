"""Qualifie et chronomètre Winograd vertical sur l'activation C64 réelle de Kirari."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch
import triton

from kernel import reuse_halo, transform_weights, vertical

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qualifier import differences, digest, essai_exclusif
from triton_bench import emit
from triton_c64 import convolution


# BM compte les paires de pixels. BN découpe les 64 canaux de sortie.
CONFIG = {
    "m32n64w4s2": (32, 64, 4, 2, 1, False, False, 64),
    "m32n32w4s2": (32, 32, 4, 2, 1, False, False, 64),
    "m64n32w4s2": (64, 32, 4, 2, 1, False, False, 64),
    "m64n64w8s2": (64, 64, 8, 2, 1, False, False, 64),
    "m32n64w4s1u3": (32, 64, 4, 1, 3, False, False, 64),
    "m32n64w4s2f32": (32, 64, 4, 2, 1, True, False, 64),
    "rowm32n64w4s2": (32, 64, 4, 2, 1, False, True, 64),
    "rowm32n64w4s1": (32, 64, 4, 1, 1, False, True, 64),
    "rowm16n64w4s2": (16, 64, 4, 2, 1, False, True, 64),
    "rowm32n64w8s2": (32, 64, 8, 2, 1, False, True, 64),
    "rowm32n64w4s3": (32, 64, 4, 3, 1, False, True, 64),
    "rowm32n64k32w4s2": (32, 64, 4, 2, 1, False, True, 32),
    "rowm32n64k32w4s1": (32, 64, 4, 1, 1, False, True, 32),
    "rowm32n64k16w4s2": (32, 64, 4, 2, 1, False, True, 16),
    "rowm32n64k16w4s3": (32, 64, 4, 3, 1, False, True, 16),
    "rowm32n64k16w4s1": (32, 64, 4, 1, 1, False, True, 16),
}
HALO = {"halom32w4s1": (32, 4, 1), "halom32w4s2": (32, 4, 2), "halom16w4s1": (16, 4, 1)}
CONFIG.update({
    "rowm32n64k32w4s1-nk": (32, 64, 4, 1, 1, False, True, 32),
    "rowm32n64k32w4s2-nk": (32, 64, 4, 2, 1, False, True, 32),
    "rowm32n64k64w4s2-nk": (32, 64, 4, 2, 1, False, True, 64),
    "rowm32n64k32w2s1": (32, 64, 2, 1, 1, False, True, 32),
    "rowm16n64k32w2s1": (16, 64, 2, 1, 1, False, True, 32),
    "rowm32n64k32w2s1-nk": (32, 64, 2, 1, 1, False, True, 32),
})


for m, n, k, warps, stages in (
    (32,32,32,2,1), (32,32,64,2,1), (64,32,32,2,1), (64,32,64,4,2),
    (64,64,32,4,1), (64,64,32,4,2), (64,64,64,4,2), (128,64,32,8,1),
):
    CONFIG[f"rowm{m}n{n}k{k}w{warps}s{stages}-layout"] = (m,n,warps,stages,1,False,True,k)


def export_score(out, reference, transient, width, height):
    path = transient / "output.f16"
    out.cpu().numpy().tofile(path)
    quality = differences(path, reference, width, height)
    if any(values["non_finis"] for values in quality.values()):
        raise ValueError("Sortie Winograd non finie")
    return {"qualite": quality, "sha_sortie": digest(path)}


def measure(graph, stream, batch):
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(24)]
    for start, end in events:
        start.record(stream)
        graph.replay()
        end.record(stream)
    stream.synchronize()
    values = [a.elapsed_time(b) * 1000 / batch for a, b in events]
    return {"mediane_us": float(np.median(values)), "p95_us": float(np.percentile(values, 95)),
            "echantillons_us": values}


def run(args, transient, width, height):
    array = np.memmap(args.fixture / "activations.f16", "<f2", "r").reshape(540, 960, 64)
    raw = (args.fixture / "poids.bin").read_bytes()
    if len(raw) != 73984:
        raise ValueError("Tailles des poids et du biais C64 incompatibles")
    weight = np.frombuffer(raw[:73728], "<f2").copy()
    bias = np.frombuffer(raw[73728:], "<f4").copy()
    transformed = transform_weights(weight)
    x, weights, bias, u = [torch.from_numpy(v).to("cuda") for v in
                           (array[:height, :width].copy(), weight, bias, transformed)]
    u_nk = u.transpose(-1, -2).contiguous()
    out = torch.empty_like(x)
    reference = args.references / f"cuda-direct-{width}x{height}.f16"
    expected = digest(reference)
    if expected not in (args.references / "SHA256SUMS").read_text().split():
        raise ValueError("Empreinte de référence inconnue")
    graphs = {}
    data = {"sha_oracle": expected, "config": {}, "passes": []}
    stream = torch.cuda.Stream()

    def direct():
        return convolution[(triton.cdiv(width * height, 64),)](
            x, weights, bias, out, width, height, 64, 3, num_warps=4, num_stages=3)

    def launch(name):
        m, n, warps, stages, unroll, fp32, row, bk = CONFIG[name]
        nk = name.endswith("-nk")
        pairs = triton.cdiv(height, 2)
        grid = (triton.cdiv(width, m), 64 // n, pairs) if row else (triton.cdiv(width * pairs, m), 64 // n)
        return vertical[grid](
            x, u_nk if nk else u, bias, out, width, height, m, n, stages, unroll, fp32, row, bk, nk,
            num_warps=warps, num_stages=stages)

    def launch_halo(settings):
        m, warps, stages = settings
        return reuse_halo[(triton.cdiv(width,m), triton.cdiv(height,2))](
            x,u,bias,out,width,height,m,stages,num_warps=warps,num_stages=stages)

    batch = 8
    with torch.cuda.stream(stream):
        stream.wait_stream(torch.cuda.default_stream())
        for name in ("direct", *args.config):
            if name == "direct":
                invoke = direct
            elif name in HALO:
                invoke = lambda: launch_halo(HALO[name])
            else:
                invoke = lambda: launch(name)
            out.fill_(float("nan"))
            executable = invoke()
            stream.synchronize()
            record = export_score(out, reference, transient, width, height)
            record["executable"] = emit(executable, args.sortie / f"{width}x{height}", name)
            data["config"][name] = record
            if name == "direct" and record["sha_sortie"] != expected:
                raise ValueError("Le témoin Triton direct doit reproduire l'oracle")
            if width != 960:
                continue
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                for _ in range(batch):
                    invoke()
            graphs[name] = graph
        if graphs:
            order = list(graphs) + list(reversed(graphs))
            for name in order:
                for _ in range(8):
                    graphs[name].replay()
                report = {"variante": name, **measure(graphs[name], stream, batch)}
                data["passes"].append(report)
                print(name, report["mediane_us"], report["p95_us"], flush=True)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fixture", "references", "sortie"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--temp", type=Path)
    parser.add_argument("--config", nargs="+", choices=[*CONFIG, *HALO], default=["m32n64w4s2", *HALO])
    args = parser.parse_args()
    args.sortie.mkdir(exist_ok=True, parents=True)
    with essai_exclusif(), tempfile.TemporaryDirectory(dir=args.temp) as td:
        temp = Path(td)
        os.environ["TRITON_CACHE_DIR"] = str(temp / "cache")
        report = {"gpu": torch.cuda.get_device_name(), "triton": triton.__version__,
                  "source": digest(Path(__file__).with_name("kernel.py"))}
        for width, height in ((31, 17), (960, 540)):
            report[f"{width}x{height}"] = run(args, temp, width, height)
            (args.sortie / "rapport.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
