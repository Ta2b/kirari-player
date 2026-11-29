"""Compile hors ligne ou compare la fin RIFE de Triton au lanceur CUDA du lecteur."""
import argparse
import ctypes
import json
from pathlib import Path
import statistics
import sys
import warnings

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from finish import FINISH_OPTIONS, finish

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "zml"))
from serie import essai_exclusif


def constants(height, width, x_pitch, y_pitch, window, motion, cubic, tile, tile_width):
    left, top, right, bottom = window
    return (height, width, triton.cdiv(height, 2), triton.cdiv(width, 2), x_pitch, y_pitch,
            left, top, right, bottom, motion, cubic, tile, tile_width)


def compile_amd(dest, tile_width):
    dest.mkdir(parents=True, exist_ok=True)
    for mode, motion, cubic in (("bilineaire", False, False), ("cubique", False, True),
                                 ("mouvement", True, False)):
        values = constants(1088, 1920, 4, 56, (0, 4, 1920, 1084), motion, cubic, 256, tile_width)
        constexprs = dict(zip(finish.arg_names[-len(values):], values, strict=True))
        signature = {name: "constexpr" if name in constexprs else "*fp16" for name in finish.arg_names}
        attrs = {(i,): [["tt.divisibility", 16]] for i in range(6)}
        source = ASTSource(finish, signature, constexprs=constexprs, attrs=attrs)
        kernel = triton.compile(source, target=GPUTarget("hip", "gfx1152", 32),
                                options={"num_warps": 4, **FINISH_OPTIONS})
        if kernel.metadata.global_scratch_size or kernel.metadata.profile_scratch_size:
            raise RuntimeError("Ce noyau nécessite un espace de travail supplémentaire")
        (dest / f"{mode}.hsaco").write_bytes(kernel.asm["hsaco"])
        print(f"{mode} gfx1152 : {len(kernel.asm['hsaco'])} octets, "
              f"{kernel.metadata.warp_size * kernel.metadata.num_warps} fils, {kernel.metadata.shared} octets partagés")


def reference(path):
    dll = ctypes.CDLL(str(path.resolve()))
    kernel = dll.rife_finish_native
    kernel.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 12 + [ctypes.c_void_p]
    kernel.restype = ctypes.c_int
    return kernel


def samples(torch, run, size):
    graph = torch.cuda.CUDAGraph()
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="The CUDA Graph is empty")
        with torch.cuda.graph(graph):
            run()
    values = []
    for _ in range(12):
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(size):
            graph.replay()
        stop.record()
        stop.synchronize()
        values.append(start.elapsed_time(stop) / size)
    return {"mediane_ms": statistics.median(values),
            "p95_ms": statistics.quantiles(values, n=20, method="inclusive")[18]}


def make_inputs(torch, height, width, x_pitch, y_pitch, identity):
    from torch.nn.functional import interpolate

    rng = torch.Generator().manual_seed(9366)
    frames = torch.rand((6, height, width), generator=rng, dtype=torch.float16)
    # Un signal spatialement cohérent sur la grande image. Les figures de bord
    # restent distinctes même lorsque la fenêtre recadrée ignore ces pixels.
    size = (max(2, height // 16), max(2, width // 16))
    smooth = torch.randn((1, 4, *size), generator=rng) * 6.0
    flow = interpolate(smooth, (height, width), mode="bilinear", align_corners=False).squeeze(0)
    head = torch.randn((52, triton.cdiv(height, 2), triton.cdiv(width, 2)), generator=rng)
    if identity:
        flow.zero_()
        head.zero_()
    if x_pitch == 4:
        previous = flow.permute(1, 2, 0).contiguous()
    else:
        previous = torch.empty((28, height, width))
        previous.fill_(91.0)
        previous[24:28] = flow
        if x_pitch == 32:
            previous = torch.nn.functional.pad(previous.permute(1, 2, 0), (0, 4)).contiguous()
    if y_pitch == 56:
        head = torch.nn.functional.pad(head.permute(1, 2, 0), (0, 4)).contiguous()
    return tuple(t.to(device="cuda", dtype=torch.float16) for t in (frames, previous, head))


def test_case(torch, native, height, width, x_pitch, y_pitch, window, mode, bench, tile_width,
              identity=False):
    cubic = mode == "cubique"
    motion = mode == "mouvement"
    frames, previous, head = make_inputs(torch, height, width, x_pitch, y_pitch, identity)
    if motion:
        shapes = ((0,), (4, height, width), (height, width))
    else:
        shapes = ((3, height, width), (0,), (0,))
    output = [torch.empty(shape, device="cuda", dtype=torch.float16) for shape in shapes]
    expected = [torch.empty_like(t) for t in output]
    for value in (*output, *expected):
        value.fill_(float("nan"))
    stream = torch.cuda.current_stream()
    tile = 256 if bench else 128
    config = constants(height, width, x_pitch, y_pitch, window, motion, cubic, tile, tile_width)
    if tile_width:
        grid = (triton.cdiv(width, tile_width), triton.cdiv(height, tile // tile_width))
    else:
        grid = (triton.cdiv(height * width, tile),)

    def run_triton():
        return finish[grid](frames, previous, head, *output, *config, num_warps=4, **FINISH_OPTIONS)

    def run_native():
        pointers = [t.data_ptr() for t in (frames, previous, head, *expected)]
        status = native(*pointers, *config[:-2], torch.cuda.current_stream().cuda_stream)
        if status:
            raise RuntimeError(f"launch_fused_finish : erreur CUDA {status}")

    run_native()
    run_triton()
    stream.synchronize()

    if identity:
        source = frames.cpu()
        left, top, right, bottom = window
        rows = torch.arange(height).clamp(top, bottom - 1)
        cols = torch.arange(width).clamp(left, right - 1)
        target = (source[:3] * 0.5 + source[3:] * 0.5)[:, rows[:, None], cols[None, :]]
        if not torch.equal(output[0].cpu(), target):
            raise RuntimeError("Échec de l'identité sur la fenêtre avec un flot nul")

    checks = []
    for result, ref in zip(output, expected, strict=True):
        if not result.numel():
            continue
        if not bool(torch.isfinite(result).all()) or not bool(torch.isfinite(ref).all()):
            raise RuntimeError("Valeurs de sortie non finies")
        diff = (result.float() - ref.float()).abs()
        different = int(torch.count_nonzero(result.view(torch.int16) != ref.view(torch.int16)))
        max_diff = float(diff.max())
        rms = float(diff.square().mean().sqrt())
        if max_diff > 0.001 or rms > 0.00004 or (identity and different):
            raise RuntimeError(f"{mode}, pas {x_pitch}/{y_pitch}, {height}×{width} : écart au CUDA "
                               f"max {max_diff}, RMS {rms}, {different} codes différents")
        checks.append({"codes_differents": different, "codes_total": result.numel(),
                       "max": max_diff, "rms": rms})

    report = {"forme": [height, width], "pas_x_y": [x_pitch, y_pitch], "fenetre": window,
              "mode": mode, "largeur_tuile": tile_width, "verifications": checks}
    if bench:
        launches = {"cuda": run_native, "triton": run_triton}
        timings = {"cuda": [], "triton": []}
        for key in ("cuda", "triton", "triton", "cuda"):
            timings[key].append(samples(torch, launches[key], bench))
        report["rejeu_abba_ms"] = timings
    print(json.dumps(report, ensure_ascii=False), flush=True)


def compare(native, bench, tile_width):
    import torch

    for mode in ("bilineaire", "cubique"):
        test_case(torch, native, 5, 7, 4, 56, (2, 1, 6, 4), mode, 0, tile_width, identity=True)
    for mode in ("bilineaire", "cubique", "mouvement"):
        for x, y in ((0, 0), (32, 56), (4, 56)):
            test_case(torch, native, 53, 71, x, y, (3, 4, 66, 45), mode, 0, tile_width)
    test_case(torch, native, 1, 1, 0, 0, (0, 0, 1, 1), "cubique", 0, tile_width, identity=True)
    if bench:
        for mode in ("bilineaire", "cubique", "mouvement"):
            test_case(torch, native, 1088, 1920, 4, 56, (0, 4, 1920, 1084), mode, bench, tile_width)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    job = parser.add_mutually_exclusive_group(required=True)
    job.add_argument("--native", type=Path, help="Bibliothèque du lanceur CUDA")
    job.add_argument("--compile-amd", type=Path, help="Dossier des HSACO gfx1152")
    parser.add_argument("--bench", type=int, default=0, help="Passes de chaque graphe du banc 1080p")
    parser.add_argument("--tile-width", type=int, choices=(0, 32, 64, 128), default=32,
                        help="Largeur de tuile 2D, ou 0 pour la grille linéaire")
    args = parser.parse_args()
    if args.bench < 0 or (args.bench and not args.native):
        parser.error("--bench nécessite --native et un nombre positif")
    if args.compile_amd:
        compile_amd(args.compile_amd, args.tile_width)
    else:
        with essai_exclusif():
            compare(reference(args.native), args.bench, args.tile_width)
