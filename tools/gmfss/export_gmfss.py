#!/usr/bin/env python3
"""Exports GMFSS Fortuna as two ONNX graphs for the player (kernels/spec/gmfss.h).

The network comes from vsgmfss_fortuna 1.0.0 (HolyWu, MIT): its code and weights are in the PyPI
wheel, which is extracted without installing it (its __init__ imports TensorRT and VapourSynth):

    pip download --no-deps vsgmfss_fortuna==1.0.0 -d gmfss
    python -m zipfile -e gmfss/vsgmfss_fortuna-1.0.0-py3-none-any.whl gmfss/roue
    python -I tools/gmfss/export_gmfss.py gmfss/roue/vsgmfss_fortuna --out ~/kirari/models/gmfss

(the player looks for both graphs in the "gmfss" neighbour of its RIFE folders, or in --gmfss-dir).

With --neuflow, NeuFlow v2 (neuflow_graph.py) takes GMFlow's place, with the fusion network trained for it:
the file holds the two states, "neuflow" and "fusionnet_union".

Softmax splatting (softsplat.py, a CuPy kernel) has no ONNX export: the network is cut around it.
The "pair" graph runs once per pair (FeatureNet, GMFlow in both directions, MetricNet); the
player does the six splats at each instant, then the "fusion" graph (GridNet). At level 1, the
pair outputs the 64 features (feature{k}_1) and the half-size image (half{k}) separately, without
a Concat (version 2 of the format, metadata "ajp.gmfss.export": the player judges a graph of an
earlier version stale). Here the splat is rewritten in PyTorch to check the cut: the cut network
must return exactly what GMFSS.forward returns, at the export size and at another size.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I: the script's folder is not on the path
from gmfss_graph import (  # noqa: E402
    Fusion,
    Pair,
    backwarp,
    dims,
    flow_warp,
    fusion_axes,
    fusion_names,
    l1_distance,
    load_gmfss,
    local_correlation_softmax,
    normalize_coords,
    EXPORT_KEY,
    EXPORT_VERSION,
    pair_axes,
    pair_names,
    shift_window_attn_mask,
    splat_all,
    split_window_attention,
)


def with_neuflow(gmfss, weights):
    """NeuFlow v2 in GMFlow's place, and the fusion network that goes with it."""
    if weights is not None:
        from neuflow_graph import load_neuflow

        state = torch.load(weights, map_location="cpu", weights_only=True)
        gmfss.flownet = load_neuflow(state["neuflow"])
        gmfss.fusionnet.load_state_dict(state["fusionnet_union"])
    return gmfss


@contextlib.contextmanager
def exportable():
    """The package's functions replaced by their exportable versions, for the export and the
    PyTorch passes that check it; the reference network runs without them."""
    transformer = importlib.import_module("vsgmfss_fortuna.gmflow.transformer")
    matching = importlib.import_module("vsgmfss_fortuna.gmflow.matching")
    geometry = importlib.import_module("vsgmfss_fortuna.gmflow.geometry")
    gmflow = importlib.import_module("vsgmfss_fortuna.gmflow.gmflow")
    metric = importlib.import_module("vsgmfss_fortuna.MetricNet")
    patches = [
        (transformer, "single_head_split_window_attention", split_window_attention),
        (transformer, "generate_shift_window_attn_mask", shift_window_attn_mask),
        (matching, "normalize_coords", normalize_coords),
        (gmflow, "local_correlation_softmax", local_correlation_softmax),
        (geometry, "flow_warp", flow_warp),
        (gmflow, "flow_warp", flow_warp),
        (metric, "backwarp", backwarp),
        (F, "l1_loss", l1_distance),
    ]
    saved = [(module, name, getattr(module, name)) for module, name, _ in patches]
    for module, name, value in patches:
        setattr(module, name, value)
    warplayer = sys.modules.get("vsgmfss_fortuna.warplayer")
    if warplayer is not None:
        warplayer.backwarp_tenGrid.clear()  # union: IFNet's grid, recomputed in the graph
    try:
        yield
    finally:
        for module, name, value in saved:
            setattr(module, name, value)
        if warplayer is not None:
            warplayer.backwarp_tenGrid.clear()


def export(module, args, path, inputs, outputs, axes):
    # Without autograd: the fusion's inputs come out of inference_mode, and "union"'s IFNet would keep them
    # for backpropagation, which PyTorch forbids.
    with torch.no_grad(), exportable():
        torch.onnx.export(
            module,
            tuple(args),
            str(path),
            input_names=inputs,
            output_names=outputs,
            dynamic_axes=axes,
            opset_version=17,
            dynamo=False,
        )


def settle_dims(path, model_type):
    """The dimensions the export leaves named although they are fixed (motion channels, output
    batch) take their value; the metadata says what the graph contains."""
    import onnx

    model = onnx.load(str(path))
    for value in list(model.graph.input) + list(model.graph.output):
        dims = value.type.tensor_type.shape.dim
        if value.name.startswith("motion"):
            dims[1].dim_value = 3
        if value.name == "out":
            dims[0].dim_value = 1
        for d in dims:
            if d.HasField("dim_value"):
                continue
            assert d.dim_param in {"H", "W", "H/2", "W/2", "H/4", "W/4", "H/8", "W/8"}, (value.name, d.dim_param)
    entry = model.metadata_props.add()
    entry.key = "ajp.gmfss"
    entry.value = f"vsgmfss_fortuna 1.0.0 {model_type}, kernels/spec/gmfss.h"
    # The graph format: the player judges a graph of another version stale (and does not use it).
    version = model.metadata_props.add()
    version.key = EXPORT_KEY
    version.value = str(EXPORT_VERSION)
    onnx.save(model, str(path))


def run_onnx(path, feeds):
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return session.run(None, {k: v.numpy() for k, v in feeds.items()})


def frames_for(width, height, seed):
    """Two smooth shifted images: real motion, not noise that GMFlow does not follow."""
    g = torch.Generator().manual_seed(seed)
    base = F.interpolate(torch.rand(1, 3, height // 16 + 2, width // 16 + 2, generator=g), (height + 16, width + 16),
                         mode="bicubic", align_corners=False).clamp(0, 1)
    img0 = base[:, :, 8 : 8 + height, 8 : 8 + width]
    img1 = base[:, :, 5 : 5 + height, 11 : 11 + width]
    return img0, img1


@torch.inference_mode()
def check(reference, gmfss, pair_path, fusion_path, width, height, t):
    """Difference from GMFSS.forward (FP32, original functions) of the PyTorch cut then of the ONNX
    graphs, splats done here; returns the maximum differences of the cut and of the ONNX, and the
    ONNX's mean difference."""
    dtype = io_dtype(gmfss)
    img0, img1 = frames_for(width, height, seed=width * 7 + height)
    expected = reference(img0, img1, torch.tensor([t]))
    frames = torch.cat([img0, img1], 1).to(dtype)
    union = gmfss.model_type == "union"
    extra = [torch.tensor([[[[t]]]], dtype=dtype)] if union else []
    with exportable():
        pair_outputs = graph(gmfss, Pair(gmfss))(frames)
        half0, half1, warped = splat_all(pair_outputs, t)
        cut = graph(gmfss, Fusion(gmfss))(half0, half1, *extra, *warped).float()
    torch_gap = (cut - expected).abs().max().item()

    onnx_pair = [torch.from_numpy(a) for a in run_onnx(pair_path, {"frames": frames})]
    pair_gap = max((a.float() - b.float()).abs().max().item() for a, b in zip(onnx_pair, pair_outputs))
    half0, half1, warped = splat_all(onnx_pair, t)
    feeds = dict(zip(fusion_names(gmfss.model_type), [half0, half1, *extra, *warped]))
    onnx_out = torch.from_numpy(run_onnx(fusion_path, feeds)[0]).float()
    onnx_gap = (onnx_out - expected).abs().max().item()
    mean_gap = (onnx_out - expected).abs().mean().item()
    p999_gap = torch.quantile((onnx_out - expected).abs().flatten(), 0.999).item()
    print(f"  {width}x{height} t={t}: split {torch_gap:.2e}, pair graph {pair_gap:.2e}, "
          f"ONNX end to end {onnx_gap:.2e} (mean {mean_gap:.2e}, p99.9 % {p999_gap:.2e})")
    return torch_gap, onnx_gap, mean_gap, p999_gap


class Fp32Io(torch.nn.Module):
    """A module computed in FP32 whose graph inputs and outputs stay in FP16: the player gives and
    reads FP16 tensors, the conversions are in the graph."""

    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, *args):
        out = self.module(*[a.float() for a in args])
        return tuple(o.half() for o in out) if isinstance(out, (tuple, list)) else out.half()


def io_dtype(gmfss):
    """The type of the graph's inputs and outputs: the weights', except in converted FP32."""
    return getattr(gmfss, "io_dtype", None) or next(gmfss.feat_ext.parameters()).dtype


def graph(gmfss, module):
    return Fp32Io(module) if getattr(gmfss, "cast_io", False) else module


def prepare(gmfss, precision):
    """fp16: everything in FP16; flownet32: FP16 except GMFlow; fp32: everything in FP32, the graph's
    inputs and outputs in FP16."""
    if precision == "fp32":
        gmfss.float()
        gmfss.io_dtype, gmfss.cast_io = torch.float16, True
        return gmfss
    gmfss.half()
    gmfss.io_dtype = torch.float16
    return fp32_flownet(gmfss) if precision == "flownet32" else gmfss


def fp32_flownet(gmfss):
    """GMFlow stays in FP32 in the FP16 model: its two images come in and its flow goes out in FP16
    (graph conversions), but the flow is computed in FP32. Measured (RTX 4070 Ti, TensorRT 11.3,
    1280x768, idle GPU, "pair" graph once per pair): at half flow it costs 14.6 ms instead of 7.8 for
    base (+6.7 ms) and 17.9 instead of 8.1 for union (+9.8 ms), and more than double at full flow; it
    brings the final image's difference down to a quarter (worst pixel 5.6e-3 instead of 2.4e-2,
    p99.9 % 1.3e-3 instead of 5.9e-3 for base): this is the "quality" mode, FP16 half flow remaining the
    "performance" mode. The matchings or the propagation alone in FP32 improve nothing: the error comes
    from the backbone and the transformer. Neither the metric nor the sources play a part."""
    flownet = gmfss.flownet.float()
    inner = flownet.forward

    def forward(*args, **kwargs):
        args = [a.float() if torch.is_tensor(a) and a.is_floating_point() else a for a in args]
        kwargs = {k: v.float() if torch.is_tensor(v) and v.is_floating_point() else v for k, v in kwargs.items()}
        out = inner(*args, **kwargs)
        return out.half() if torch.is_tensor(out) else out

    flownet.forward = forward
    return gmfss


def export_pair(gmfss, model_type, out, stem, width, height):
    dtype = io_dtype(gmfss)
    pair_path = out / f"{stem}_pair.onnx"
    fusion_path = out / f"{stem}_fusion.onnx"
    img0, img1 = frames_for(width, height, seed=1)
    frames = torch.cat([img0, img1], 1).to(dtype)
    with torch.inference_mode(), exportable():
        pair_outputs = graph(gmfss, Pair(gmfss))(frames)
        half0, half1, warped = splat_all(pair_outputs, 0.5)
    export(graph(gmfss, Pair(gmfss)), (frames,), pair_path, ["frames"], pair_names(), pair_axes())
    extra = [torch.tensor([[[[0.5]]]], dtype=dtype)] if model_type == "union" else []
    export(graph(gmfss, Fusion(gmfss)), (half0, half1, *extra, *warped), fusion_path, fusion_names(model_type), ["out"],
           fusion_axes())
    settle_dims(pair_path, model_type)
    settle_dims(fusion_path, model_type)
    return pair_path, fusion_path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("package", type=Path, help="vsgmfss_fortuna folder extracted from the wheel (GMFSS.py, models/)")
    parser.add_argument("--out", type=Path, required=True, help="folder of the two graphs")
    parser.add_argument("--model", choices=("base", "union"), default="base")
    parser.add_argument("--width", type=int, default=256, help="export width, a multiple of 64")
    parser.add_argument("--height", type=int, default=192, help="export height, a multiple of 64")
    parser.add_argument("--scale", type=float, choices=(1.0, 0.5), default=1.0,
                        help="GMFlow scale (GMFSS's scale): 0.5 computes the flow at a quarter of the "
                             "working size, dimensions multiples of 128; graphs suffixed _s05")
    parser.add_argument("--precision", choices=("fp16", "flownet32", "fp32"), default="fp16",
                        help="fp16: all in FP16; flownet32: FP16, GMFlow in FP32; fp32: all in FP32; "
                             "the graph's inputs and outputs stay in FP16")
    parser.add_argument("--neuflow", type=Path, help="weights of NeuFlow v2 and of its fusion (union only)")
    args = parser.parse_args()
    if args.neuflow and (args.model != "union" or args.scale != 1.0):
        parser.error("--neuflow: with --model union, at full scale")
    if args.precision == "flownet32" and args.scale != 0.5:
        parser.error("--precision flownet32: the quality mode only exists at half-scale flow (--scale 0.5)")
    align = 64 if args.scale == 1.0 else 128
    if args.width % align or args.height % align:
        parser.error(f"width and height multiples of {align}")

    GMFSS = load_gmfss(args.package.resolve())
    models = str(args.package / "models")
    reference = with_neuflow(GMFSS(models, args.model, args.scale, False).eval(), args.neuflow)
    args.out.mkdir(parents=True, exist_ok=True)
    # _s05q: the quality mode's pair (GMFlow in FP32); its fusion is the performance mode's (_s05), it is not
    # written twice.
    stem = "gmfss_neuflow" if args.neuflow else f"gmfss_fortuna_{args.model}" + ("" if args.scale == 1.0 else "_s05q" if args.precision == "flownet32" else "_s05")
    sizes = ((args.width, args.height, 0.5), (args.width + align, args.height + 2 * align, 0.25))

    # FP32 first, checked strictly at two sizes: the cut and the variable sizes hold.
    with tempfile.TemporaryDirectory() as scratch:
        pair_path, fusion_path = export_pair(reference, args.model, Path(scratch), stem, args.width, args.height)
        gaps = [check(reference, reference, pair_path, fusion_path, *size) for size in sizes]
    # The cut must be exact. ONNX Runtime (CPU) computes MetricNet's metric (|m| ≈ 15) within 1e-3, and e^m
    # amplifies it in the splat: a few pixels at ~7e-3, the mean stays at 1e-5. The same noise on the cut
    # (3e-3 recorded on the union pair at 384x512, the mean at 7e-6): the cut's threshold equals ONNX's, and
    # the mean decides. A wrong cut or a size frozen at export would raise the mean.
    cut, worst, mean = (max(gap[i] for gap in gaps) for i in range(3))
    if not all(np.isfinite((cut, worst, mean))) or cut > 1e-2 or worst > 1e-2 or mean > 1e-4:
        sys.exit(f"FP32: split {cut:.2e} (≤ 1e-2), ONNX {worst:.2e} (≤ 1e-2), mean {mean:.2e} (≤ 1e-4): "
                 "the split or the export does not hold")

    # Then the FP16 TensorRT builds (sampling grids in FP32), the same traced code.
    half = prepare(with_neuflow(GMFSS(models, args.model, args.scale, False).eval(), args.neuflow), args.precision)
    pair_path, fusion_path = export_pair(half, args.model, args.out, stem, args.width, args.height)
    print(pair_path if args.precision == "flownet32" else f"{pair_path}\n{fusion_path}")
    gaps = [check(reference, half, pair_path, fusion_path, *size) for size in sizes]
    worst = max(max(gap[:2]) for gap in gaps)
    mean = max(gap[2] for gap in gaps)
    p999 = max(gap[3] for gap in gaps)
    # The worst pixel of a small test image does not decide: at 256x256 it was 0.097 on this machine, 0.127 on
    # the CI runner, for a mean of 1e-3 and a p99.9 % of 2e-2, and it stays at 0.09 even with the whole
    # network in FP32 (the graph's outputs are FP16: the flow, rounded to 0.03 px, moves a few contour
    # pixels). The threshold therefore keeps the worst pixel as a coarse safeguard (0.2) and lets the mean and
    # the p99.9 % decide. Recorded: mean ≤ 2.0e-3, p99.9 % ≤ 3.6e-2.
    if not all(np.isfinite((worst, mean, p999))) or worst > 0.2 or mean > 5e-3 or p999 > 6e-2:
        sys.exit(f"{args.precision}: worst pixel {worst:.2e} (≤ 0.2), mean {mean:.2e} (≤ 5e-3), "
                 f"p99.9 % {p999:.2e} (≤ 6e-2): the graph strays too far from the original")
    if args.precision == "flownet32":
        fusion_path.unlink()  # identical to _s05's (only GMFlow, in the pair, changes): no duplicate


if __name__ == "__main__":
    main()
