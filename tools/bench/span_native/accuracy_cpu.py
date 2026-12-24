"""The correctness of native SPAN on the processor, in the cloud, from what the PC exported (bench.sh, EXPORT).

The PC only does the times and one output of each kernel mode; this script recomputes the original model in FP32
through ONNX Runtime on the processor (tools/bench/quality/fp32.py), on the same input, and gives the difference
of each output: PSNR (peak 1), largest difference, non-finite values. It also says whether the output without
bands and the one with shared weights are the same, to the bit, as the default's: neither the bands (the order of
the tiles) nor the shared weights (where the weights come from) change a sum (docs/cuda-kernels.md).

    python3 -I tools/bench/span_native/accuracy_cpu.py FOLDER [FOLDER…]

FOLDER, one per model (bench.sh writes it): model.onnx, dims.txt ("H W"), input.f16 (3×H×W, the input as the
kernels read it), and for each mode <mode>.p0.f16, .p1.f16, .p2.f16 (the three planes of the output, 2H×2W each,
under 20 MB per file). Little-endian half floats, as the kernels write them.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "quality"))
import fp32  # noqa: E402  (tools/bench/quality)

MODES = (("f16", "native f16, the player's bands"), ("b0", "native f16, without bands"),
         ("pp", "native f16, shared weights"), ("wg", "native f16, Winograd (other rounding, not the same bits)"),
         ("f32", "native f32"))
# The modes that must give the default's output to the bit.
SAME = (("b0", "bands", "without bands"), ("pp", "shared weights", "of the shared weights"))


def read_(folder):
    h, w = (int(v) for v in (folder / "dims.txt").read_text().split())
    input_ = np.fromfile(folder / "input.f16", dtype="<f2")
    if input_.size != 3 * h * w:
        raise SystemExit(f"{folder}/input.f16: {input_.size} values, {3 * h * w} expected")
    outputs = {}
    for mode, _ in MODES:
        plans = [folder / f"{mode}.p{c}.f16" for c in range(3)]
        if not all(p.exists() for p in plans):
            continue
        values = [np.fromfile(p, dtype="<f2") for p in plans]
        if any(v.size != 4 * h * w for v in values):
            raise SystemExit(f"{folder}/{mode}: a plane does not have {4 * h * w} values")
        outputs[mode] = np.stack(values).reshape(1, 3, 2 * h, 2 * w)
    return h, w, input_.reshape(1, 3, h, w), outputs


def reference(model, input_):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(fp32.promoted_bytes(str(model)), options, providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    return session.run(None, {name: input_.astype(np.float32)})[0].astype(np.float64)


def gap(output, ref):
    d = output.astype(np.float64) - ref
    finite = np.isfinite(d)
    mse = float(np.mean(d[finite] ** 2)) if finite.any() else float("inf")
    psnr = 10.0 * np.log10(1.0 / mse) if mse > 0.0 else float("inf")
    worst = float(np.max(np.abs(d[finite]))) if finite.any() else float("nan")
    return psnr, worst, int(d.size - finite.sum())


def judge(folder):
    h, w, input_, outputs = read_(folder)
    if not outputs:
        raise SystemExit(f"{folder}: no exported output")
    ref = reference(folder / "model.onnx", input_)
    if ref.shape != (1, 3, 2 * h, 2 * w):
        raise SystemExit(f"{folder}: the reference outputs {ref.shape}, (1, 3, {2 * h}, {2 * w}) expected")
    print(f"## {folder.name} ({w}×{h} → {2 * w}×{2 * h}), against ONNX Runtime FP32 on the CPU")
    for mode, content in MODES:
        if mode in outputs:
            psnr, worst, non_finite = gap(outputs[mode], ref)
            print(f"{content}: {psnr:.2f} dB, largest difference {worst:.5f}, non-finite {non_finite}")
    for mode, name, content in SAME:
        if "f16" in outputs and mode in outputs:
            a, b = outputs["f16"].view(np.uint16), outputs[mode].view(np.uint16)
            different = int(np.count_nonzero(a != b))
            print(f"{name}: default output bit-identical to the one {content}" if different == 0
                  else f"{name}: {different} values differ between the default and the output {content}")


def main(argv):
    if not argv:
        raise SystemExit(__doc__)
    for file_path in argv:
        judge(Path(file_path))


if __name__ == "__main__":
    main(sys.argv[1:])
