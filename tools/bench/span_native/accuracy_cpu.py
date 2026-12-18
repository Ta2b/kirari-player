"""The correctness of native SPAN on the processor, in the cloud, from what the PC exported (bench.sh, EXPORT).

The PC only does the times and one output of each kernel mode; this script recomputes the original model in FP32
through ONNX Runtime on the processor (tools/bench/quality/fp32.py), on the same input, and gives the difference
of each output: PSNR (peak 1), largest difference, non-finite values. It also says whether the output without
bands and the one with shared weights are the same, to the bit, as the default's: neither the bands (the order of
the tiles) nor the shared weights (where the weights come from) change a sum (docs/engines.md).

    python3 -I tools/bench/span_native/accuracy_cpu.py FOLDER [FOLDER…]

FOLDER, one per model (bench.sh writes it): modele.onnx, dims.txt ("H W"), entree.f16 (3×H×W, the input as the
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
MEMES = (("b0", "bands", "without bands"), ("pp", "shared weights", "of the shared weights"))


def lire(dossier):
    h, w = (int(v) for v in (dossier / "dims.txt").read_text().split())
    entree = np.fromfile(dossier / "entree.f16", dtype="<f2")
    if entree.size != 3 * h * w:
        raise SystemExit(f"{dossier}/entree.f16: {entree.size} values, {3 * h * w} expected")
    sorties = {}
    for mode, _ in MODES:
        plans = [dossier / f"{mode}.p{c}.f16" for c in range(3)]
        if not all(p.exists() for p in plans):
            continue
        valeurs = [np.fromfile(p, dtype="<f2") for p in plans]
        if any(v.size != 4 * h * w for v in valeurs):
            raise SystemExit(f"{dossier}/{mode}: a plane does not have {4 * h * w} values")
        sorties[mode] = np.stack(valeurs).reshape(1, 3, 2 * h, 2 * w)
    return h, w, entree.reshape(1, 3, h, w), sorties


def reference(modele, entree):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(fp32.promoted_bytes(str(modele)), options, providers=["CPUExecutionProvider"])
    nom = session.get_inputs()[0].name
    return session.run(None, {nom: entree.astype(np.float32)})[0].astype(np.float64)


def ecart(sortie, ref):
    d = sortie.astype(np.float64) - ref
    finies = np.isfinite(d)
    mse = float(np.mean(d[finies] ** 2)) if finies.any() else float("inf")
    psnr = 10.0 * np.log10(1.0 / mse) if mse > 0.0 else float("inf")
    pire = float(np.max(np.abs(d[finies]))) if finies.any() else float("nan")
    return psnr, pire, int(d.size - finies.sum())


def juger(dossier):
    h, w, entree, sorties = lire(dossier)
    if not sorties:
        raise SystemExit(f"{dossier}: no exported output")
    ref = reference(dossier / "modele.onnx", entree)
    if ref.shape != (1, 3, 2 * h, 2 * w):
        raise SystemExit(f"{dossier}: the reference outputs {ref.shape}, (1, 3, {2 * h}, {2 * w}) expected")
    print(f"## {dossier.name} ({w}×{h} → {2 * w}×{2 * h}), against ONNX Runtime FP32 on the CPU")
    for mode, texte in MODES:
        if mode in sorties:
            psnr, pire, non_finies = ecart(sorties[mode], ref)
            print(f"{texte}: {psnr:.2f} dB, largest difference {pire:.5f}, non-finite {non_finies}")
    for mode, nom, texte in MEMES:
        if "f16" in sorties and mode in sorties:
            a, b = sorties["f16"].view(np.uint16), sorties[mode].view(np.uint16)
            differentes = int(np.count_nonzero(a != b))
            print(f"{nom}: default output bit-identical to the one {texte}" if differentes == 0
                  else f"{nom}: {differentes} values differ between the default and the output {texte}")


def main(argv):
    if not argv:
        raise SystemExit(__doc__)
    for chemin in argv:
        juger(Path(chemin))


if __name__ == "__main__":
    main(sys.argv[1:])
