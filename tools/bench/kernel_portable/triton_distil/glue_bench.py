"""Compile la colle B0→B1 et vérifie les plans de X1 sur le graphe officiel."""

import argparse
import ctypes
from pathlib import Path

import numpy as np
import triton

from body_bench import compile_kernel, snr
from glue import drba_glue


H, W, BLOCK = 136, 240, 128
FULL_H, FULL_W = 1088, 1920
OPTIONS = dict(num_warps=4, enable_fp_fusion=False)


def grid_for(h, w):
    return triton.cdiv(h * w, BLOCK), 3, 1


def aot(destination, architecture, stage):
    h, w = H * stage, W * stage
    constants = dict(H=h, W=w, BLOCK=BLOCK)
    binary, extension = compile_kernel(drba_glue, constants, architecture)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / f"drba_glue{stage}.{extension}").write_bytes(binary.asm[extension])
    print(binary.name, grid_for(h, w), binary.metadata.num_warps * binary.metadata.warp_size,
          binary.metadata.shared)


def cut_captures(model_path, pairs_dir, tensors):
    import onnx
    from onnx import TensorProto, helper
    import onnxruntime as ort

    model = onnx.load(model_path)
    names = [name for name, _ in tensors]
    del model.graph.output[:]
    model.graph.output.extend([helper.make_tensor_value_info(name, TensorProto.FLOAT16, [1, *shape])
                               for name, shape in tensors])
    settings = ort.SessionOptions()
    settings.intra_op_num_threads = 2
    engine = ort.InferenceSession(model.SerializeToString(), settings, providers=["CPUExecutionProvider"])
    for tag in ("960.40", "983.00"):
        pairs = np.fromfile(pairs_dir / f"paire-{tag}.f16", "<f2").reshape(2, 1, 7, FULL_H, FULL_W)
        for t in (0.25, 0.6875):
            pairs[:, :, 6] = np.float16(t)
            outputs = engine.run(names, {"pair01": pairs[0], "pair12": pairs[1]})
            yield f"{tag} t={t}", pairs, [x[0] for x in outputs]


def reference(model_path, pairs_dir):
    tensors = [
        ("/block0/lastconv/lastconv.0/ConvTranspose_output_0", (52, H // 4, W // 4)),
        ("/block1/Concat_output_0", (109, H, W)),
    ]
    for tag, pairs, (head, x) in cut_captures(model_path, pairs_dir, tensors):
        if not np.all(x[95] == np.float16(2 * pairs[0, 0, 6, 0, 0])):
            raise ValueError("Plan du temps X1 inattendu dans la capture CPU")
        yield tag, pairs[0].copy(), head, x


def launch_native(path):
    launch = ctypes.CDLL(str(path)).kirari_distil_glue
    launch.argtypes = [ctypes.c_int] * 4 + [ctypes.c_void_p] * 4
    launch.restype = ctypes.c_int
    return launch


def qualify(args):
    import torch
    from bench import capture, essai_exclusif, measure

    native = launch_native(args.cuda_reference) if args.cuda_reference else None
    cases = list(reference(args.model, args.pairs))
    with essai_exclusif():
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            for label, pair, head, expected in cases:
                seed = expected.copy()
                seed[57:95] = np.nan
                seed[96:109] = np.nan
                head_gpu = torch.as_tensor(head, device="cuda")
                pair_gpu = torch.as_tensor(pair, device="cuda") if native else None
                x = torch.as_tensor(seed, device="cuda")

                def run():
                    drba_glue[grid_for(H, W)](head_gpu, x, H, W, BLOCK, **OPTIONS)

                def run_native():
                    status = native(H, W, FULL_H, FULL_W, head_gpu.data_ptr(), pair_gpu.data_ptr(),
                                    x.data_ptr(), stream.cuda_stream)
                    if status:
                        raise RuntimeError(f"Colle CUDA DistilDRBA en erreur ({status})")

                print(label, flush=True)
                run()
                actual = x.cpu().numpy()
                if not np.isfinite(actual).all():
                    raise ValueError("Plan dynamique X1 incomplet ou non fini")
                if not np.array_equal(actual[:57].view("<u2"), seed[:57].view("<u2")):
                    raise ValueError("Les plans fixes X1 ont changé")
                if not np.array_equal(actual[95].view("<u2"), seed[95].view("<u2")):
                    raise ValueError("Le plan du temps X1 a changé")
                for group, planes in (("warps RVB", slice(57, 63)), ("warps encodage", slice(63, 95)),
                                      ("contrôles", slice(96, 109))):
                    quality = snr(actual[planes], expected[planes])
                    print(f"  {group} / ORT · {quality:.2f} dB", flush=True)
                    if quality < 50:
                        raise ValueError(f"Colle X1 hors tolérance pour les plans {group}")
                if native:
                    x.copy_(torch.as_tensor(seed))
                    run_native()
                    ref = x.cpu().numpy()
                    different = np.count_nonzero(actual.view("<u2") != ref.view("<u2"))
                    print(f"  X1 / CUDA · {different}/{actual.size} codes différents", flush=True)
                    if different:
                        raise ValueError("Différence FP16 face à la colle CUDA")
                if args.temps:
                    paths = {"CUDA": run_native, "Triton": run} if native else {"Triton": run}
                    graphs = {name: capture(stream, op) for name, op in paths.items()}
                    samples = {name: [] for name in paths}
                    order = tuple(paths)
                    for name in (order + order[::-1]) * 2:
                        samples[name].extend(measure(stream, graphs[name]))
                    for name, times in samples.items():
                        median, p95 = np.percentile(times, (50, 95))
                        print(f"  {name} · {median:.2f} µs de médiane · p95 {p95:.2f} µs", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="operation", required=True)
    build = subparsers.add_parser("aot")
    build.add_argument("architecture", choices=("sm89", "gfx1152"))
    build.add_argument("destination", type=Path)
    build.add_argument("--etage", dest="stage", type=int, choices=(1, 2), default=1)
    test = subparsers.add_parser("qualifier")
    test.add_argument("model", type=Path)
    test.add_argument("pairs", type=Path)
    test.add_argument("--cuda-reference", type=Path)
    test.add_argument("--temps", action="store_true")
    args = parser.parse_args()
    if args.operation == "aot":
        aot(args.destination, args.architecture, args.stage)
    else:
        qualify(args)
