"""Compare le recalage DistilDRBA Triton aux conventions du lecteur et au CUDA natif."""

import argparse
import ctypes
from pathlib import Path
import sys

import numpy as np
import torch
import triton

from finish import finish_motion, finish_rgb, finish_rgb_tile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "zml"))
from serie import essai_exclusif


def half_round(array):
    return array.astype(np.float16).astype(np.float32)


def fma(a, b, c):
    return (a.astype(np.float64) * b.astype(np.float64) + c.astype(np.float64)).astype(np.float32)


def gather(image, x, y):
    """Lecture FP32, coins alignés et bord répété."""
    h, w = image.shape
    x, y = np.clip(x, 0, w - 1), np.clip(y, 0, h - 1)
    x0, y0 = x.astype(np.int32), y.astype(np.int32)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    wx = x - x0.astype(np.float32)
    wy = y - y0.astype(np.float32)
    upper = fma(image[y0, x0], 1 - wx, image[y0, x1] * wx)
    lower = fma(image[y1, x0], 1 - wx, image[y1, x1] * wx)
    return half_round(fma(upper, 1 - wy, lower * wy))


def reference_resize(head, height, width, scale):
    """Retourne les cinq plans arrondis à FP16 après le Resize de la tête CRD."""
    y, x = np.indices((height, width), dtype=np.float32)
    # On matérialise le DepthToSpace CRD, à la différence du noyau.
    head = head[:20].reshape(5, 2, 2, height // (2 * scale), width // (2 * scale))
    depth_to_space = head.transpose(0, 3, 1, 4, 2).reshape(5, height // scale, width // scale)
    sx, sy = (x + 0.5) / scale - 0.5, (y + 0.5) / scale - 0.5
    return np.stack([gather(p.astype(np.float32), sx, sy) for p in depth_to_space])


def reference_motion(head, height, width, scale):
    values = reference_resize(head, height, width, scale)
    return (values[:4] * scale).astype(np.float16), (1.0 / (1.0 + np.exp(-values[4]))).astype(np.float16)


def reference(head, pairs, scale):
    _, _, height, width = pairs.shape
    y, x = np.indices((height, width), dtype=np.float32)
    flow, mask = reference_motion(head, height, width, scale)
    weights = mask.astype(np.float32)
    before = np.clip((1.0 - 2.0 * np.float32(pairs[0, 6, 0, 0])) * 4096.0, 0.0, 1.0) >= 0.5
    side = pairs[0, :3] if before else pairs[1, 3:6]
    complement = half_round(1.0 - weights)
    rgb = np.empty((3, height, width), dtype=np.float16)
    for channel in range(3):
        center = gather(pairs[0, 3 + channel].astype(np.float32), x + flow[0], y + flow[1])
        other = gather(side[channel].astype(np.float32), x + flow[2], y + flow[3])
        rgb[channel] = half_round(center * weights) + half_round(other * complement)
    return rgb, flow, mask


def cases(data):
    rng = np.random.default_rng(3218)
    for scale, width, height in ((4, 360, 280), (8, 336, 272)):
        pairs = rng.uniform(0, 1, (2, 7, height, width)).astype(np.float16)
        shape = (52, height // (2 * scale), width // (2 * scale))
        head = rng.uniform(-4, 4, shape).astype(np.float16)
        for tau in (0.5, 1.0, 1.375):
            pairs[0, 6] = tau / 2
            yield f"bords-{scale}-tau-{tau}", scale, head, pairs, True
    if data:
        for tag in ("960.40", "983.00"):
            # Fixtures de la tête native, générées par le banc CUDA DistilDRBA.
            pairs = np.fromfile(data / f"paire-{tag}.f16", "<f2").reshape(2, 7, 1088, 1920)
            head = np.fromfile(data / f"sortie-{tag}.f16", "<f2").reshape(52, 136, 240)
            yield tag, 4, head, pairs, False


def check(actual, expected, max_ulp, label):
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError(f"{label} contient des valeurs non finies")
    # La différence signée conserve l'ordre numérique autour de zéro.
    def ordered(fp16):
        bits = fp16.view(np.uint16).astype(np.int32)
        magnitude = bits & 0x7fff
        return np.where(bits & 0x8000, -magnitude, magnitude)
    ulps = np.abs(ordered(actual) - ordered(expected))
    different = np.count_nonzero(actual.view(np.uint16) != expected.view(np.uint16))
    distance = int(ulps.max())
    print(f"  {label} · {different}/{actual.size} codes différents · max {distance} ULP", flush=True)
    if distance > max_ulp:
        index = np.unravel_index(ulps.argmax(), ulps.shape)
        raise ValueError(f"{label} · {index} · Triton {actual[index]} · témoin {expected[index]}")


def native_op(library):
    driver = ctypes.CDLL(str(library)).kirari_distil_finish
    driver.argtypes = [ctypes.c_int] * 4 + [ctypes.c_void_p] * 7
    driver.restype = ctypes.c_int

    def launch(head, pairs, rgb, flow, mask, scale, pitch, image, stream):
        h, w = rgb.shape[1:]
        status = driver(h, w, scale, pitch, head.data_ptr(), pairs[0].data_ptr(), pairs[1].data_ptr(),
                        rgb.data_ptr() if image else None, None if image else flow.data_ptr(),
                        None if image else mask.data_ptr(), stream.cuda_stream)
        if status:
            raise RuntimeError(f"Noyau CUDA DistilDRBA en erreur ({status})")
    return launch


def capture(stream, run):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        run()
    return graph


def measure(stream, graph):
    for _ in range(12):
        graph.replay()
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
              for _ in range(64)]
    for start, end in events:
        start.record(stream)
        graph.replay()
        end.record(stream)
    stream.synchronize()
    return [1000 * start.elapsed_time(end) for start, end in events]


def variant(stream, native, head, pairs, scale, pitch, cpu, image, timing, compare_rgb_direct):
    h, w = pairs.shape[-2:]
    if pitch:
        packed = np.zeros((head.shape[1], head.shape[2], pitch), dtype=np.float16)
        packed[..., : min(pitch, 52)] = head[:pitch].transpose(1, 2, 0)
    else:
        packed = head
    head_gpu = torch.as_tensor(packed, device="cuda")
    rgb = torch.empty((3, h, w), dtype=torch.float16, device="cuda")
    flow = torch.empty((4, h, w), dtype=torch.float16, device="cuda")
    mask = torch.empty((h, w), dtype=torch.float16, device="cuda")
    opts = dict(num_warps=4, enable_fp_fusion=False)

    def run():
        if image:
            block = 128
            finish_rgb_tile[(triton.cdiv(w, block), h)](
                head_gpu, pairs[0], pairs[1], rgb, h, w, scale, pitch, block, **opts)
        else:
            block = 128
            finish_motion[(triton.cdiv(h * w // 2, block),)](
                head_gpu, flow, mask, h, w, scale, pitch, block, **opts)

    def run_native():
        native(head_gpu, pairs, rgb, flow, mask, scale, pitch, image, stream)

    def run_direct():
        block = 64
        finish_rgb[(triton.cdiv(h * w, block),)](
            head_gpu, pairs[0], pairs[1], rgb, h, w, scale, pitch, block, **opts)

    def outputs():
        return (rgb.cpu().numpy(),) if image else (flow.cpu().numpy(), mask.cpu().numpy())

    names = ("RGB",) if image else ("flot", "masque")
    run()
    result = outputs()
    if cpu is not None:
        expected = cpu[:1] if image else cpu[1:]
        # Le flot n'appelle aucune fonction transcendante. Le RGB hérite de l'arrondi du masque.
        bounds = (2,) if image else (0, 1)
        for actual, ref, bound, name in zip(result, expected, bounds, names, strict=True):
            check(actual, ref, bound, f"CPU {name}")
    if native:
        run_native()
        for actual, ref, name in zip(result, outputs(), names, strict=True):
            check(actual, ref, 0, f"CUDA {name}")
            if not np.array_equal(actual.view(np.uint16), ref.view(np.uint16)):
                raise ValueError(f"CUDA {name} diffère dans les codes de zéro")
    if compare_rgb_direct:
        run_direct()
        for actual, ref in zip(outputs(), result, strict=True):
            check(actual, ref, 0, "Triton tuile / Triton direct RGB")
            if not np.array_equal(actual.view(np.uint16), ref.view(np.uint16)):
                raise ValueError("Triton tuile RGB diffère dans les codes de zéro")
    if timing:
        graphs = {"Triton": capture(stream, run)}
        if native:
            graphs["CUDA"] = capture(stream, run_native)
        if compare_rgb_direct:
            graphs["Triton direct"] = capture(stream, run_direct)
        samples = {label: [] for label in graphs}
        order = [name for name in ("CUDA", "Triton direct", "Triton") if name in graphs]
        for label in (order + order[::-1]) * 2:
            samples[label].extend(measure(stream, graphs[label]))
        for label, values in samples.items():
            median, p95 = np.percentile(values, (50, 95))
            print(f"  {label} · {median:.2f} µs de médiane · p95 {p95:.2f} µs", flush=True)


def main(args):
    native = native_op(args.cuda_reference) if args.cuda_reference else None
    with essai_exclusif():
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            for label, scale, head, pair_input, synthetic in cases(args.data):
                reference_cpu = reference(head, pair_input, scale) if synthetic or not native else None
                pairs = torch.as_tensor(pair_input, device="cuda")
                for pitch, image in ((0, False), (24, False), (56, False), (0, True), (24, True)):
                    if args.movement_only and image:
                        continue
                    if args.compare_rgb_direct and not image:
                        continue
                    print(f"{label} · pas {pitch} · {'RGB' if image else 'mouvement'}", flush=True)
                    variant(stream, native, head, pairs, scale, pitch, reference_cpu, image,
                            args.temps and not synthetic, args.compare_rgb_direct)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--cuda-reference", type=Path)
    subtest = parser.add_mutually_exclusive_group()
    subtest.add_argument("--movement-only", action="store_true")
    subtest.add_argument("--compare-rgb-direct", action="store_true")
    parser.add_argument("--temps", action="store_true")
    main(parser.parse_args())
