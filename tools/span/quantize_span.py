#!/usr/bin/env python3
"""INT8 SPAN for the Performance notch under Vulkan: symmetric INT8 Q/DQ nodes placed by onnxruntime
(quantize_static, weights per channel, activations per tensor), calibrated on anime images.

INT8 is a speed option: the receipt records PSNR and SSIM against the original model, without a threshold (the
Balanced notch keeps FP16). The menu states that loss (app/play/ui/menu/settings_chain_tabs.cpp) and that the
speed gain is not measured; update both when a receipt changes or a gain is measured. The player takes the variant under Vulkan, where INT8 has a fast kernel (dot4 products
or INT8 tiles, gpu/vulkan/backend/device/family.h), when the receipt names this SPAN's SHA-256
(app/play/engines/span_variants.h); lowering folds the Q/DQ into the Convs (lower/onnx_fp8.h).

The corpus: 8-bit SDR anime images, taken from your videos, for example
    ffmpeg -i episode.mkv -vf "select=not(mod(n\\,480))" -fps_mode vfr corpus/ep01_%04d.png
It must contain no output of RTX HDR, TrueHDR or RTX Video (NVIDIA licence: no training or tuning on their
outputs). The script refuses files whose path suggests it and any image of more than 8 bits per channel. A fifth
of the images (chosen by their SHA-256) is used for the receipt's measurement, never for calibration: at least 40
are needed.

The INT8 model is derived from AnimeJaNai's weights (CC BY-NC-SA 4.0): it is shared under the same terms, without
commercial use and with attribution (THIRD_PARTY_NOTICES.md).

    pip install onnx onnxruntime numpy pillow
    python -I tools/span/quantize_span.py 2x_AnimeJaNai_HD_V3_….onnx --corpus images/ --out modeles/

Writes into --out "<name>-int8-<first 16 digits of the source FP16 model's SHA-256>.onnx" and its ".toml" receipt.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper

MIN_CORPUS, MIN_VALIDATION = 40, 8  # two frames do not show the risky scenes
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
HDR_SUFFIXES = {".exr", ".hdr", ".jxr", ".avif", ".heic", ".heif", ".tif", ".tiff"}
NVIDIA_OUTPUTS = re.compile(r"rtx[ _.-]?(hdr|vsr|video)|true[ _.-]?hdr|nvidia[ _.-]?(hdr|vsr)", re.IGNORECASE)
F32, F16 = TensorProto.FLOAT, TensorProto.FLOAT16


def fail(message: str) -> None:
    sys.exit(f"quantize_span: {message}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def png_bit_depth(path: Path) -> int:
    head = path.read_bytes()[:25]
    return head[24] if head[:8] == b"\x89PNG\r\n\x1a\n" and len(head) == 25 else 8


def corpus(folder: Path) -> tuple[list[Path], list[Path], str]:
    """Calibration and validation images, and the corpus digest for the receipt."""
    images = []
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        relative = path.relative_to(folder).as_posix()
        if NVIDIA_OUTPUTS.search(relative):
            fail(f"{relative}: output of RTX HDR, TrueHDR or RTX Video? Remove it from the corpus (NVIDIA licence)")
        suffix = path.suffix.lower()
        if suffix in HDR_SUFFIXES:
            fail(f"{relative}: HDR or more than 8-bit format refused, convert to 8-bit PNG")
        if suffix not in IMAGE_SUFFIXES:
            continue
        if suffix == ".png" and png_bit_depth(path) > 8:
            fail(f"{relative}: PNG with more than 8 bits per channel refused (SPAN reads SDR images)")
        images.append((sha256_file(path), path))
    images.sort()
    if len(images) < MIN_CORPUS:
        fail(f"{folder}: {len(images)} images, {MIN_CORPUS} at least ({MIN_CORPUS - MIN_VALIDATION} for calibration, "
             f"{MIN_VALIDATION} for validation)")
    calibration = [p for i, (_, p) in enumerate(images) if i % 5 != 4]
    validation = [p for i, (_, p) in enumerate(images) if i % 5 == 4]
    manifest = hashlib.sha256("\n".join(sha for sha, _ in images).encode()).hexdigest()
    return calibration, validation, manifest


def load_rgb(path: Path) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return rgb.transpose(2, 0, 1)  # CHW, like the player's ingestion


def crops(images: list[Path], size: int, count: int, seed: int) -> np.ndarray:
    """count random size × size crops (fixed seed), spread over the images."""
    rng = np.random.default_rng(seed)
    out = np.empty((count, 3, size, size), dtype=np.float32)
    for i in range(count):
        image = load_rgb(images[i % len(images)])
        _, h, w = image.shape
        if h < size or w < size:
            fail(f"{images[i % len(images)]}: {w}x{h}, smaller than the crop {size}")
        y = int(rng.integers(0, h - size + 1))
        x = int(rng.integers(0, w - size + 1))
        out[i] = image[:, y : y + size, x : x + size]
    return out


def center(image: np.ndarray, width: int, height: int) -> np.ndarray:
    _, h, w = image.shape
    width, height = min(width, w), min(height, h)
    y, x = (h - height) // 2, (w - width) // 2
    return image[:, y : y + height, x : x + width]


def to_float32(model: onnx.ModelProto) -> onnx.ModelProto:
    """The FP16 model in FP32: onnxruntime calibrates and quantises in FP32."""
    graph = model.graph
    for i, tensor in enumerate(graph.initializer):
        if tensor.data_type == F16:
            graph.initializer[i].CopyFrom(numpy_helper.from_array(numpy_helper.to_array(tensor).astype(np.float32), tensor.name))
    for value in list(graph.input) + list(graph.output) + list(graph.value_info):
        if value.type.tensor_type.elem_type == F16:
            value.type.tensor_type.elem_type = F32
    for node in graph.node:
        for attribute in node.attribute:
            if node.op_type == "Cast" and attribute.name == "to" and attribute.i == F16:
                attribute.i = F32
            if attribute.type == onnx.AttributeProto.TENSOR and attribute.t.data_type == F16:
                attribute.t.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(attribute.t).astype(np.float32), attribute.t.name))
            if attribute.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS):
                fail(f"node {node.name} ({node.op_type}) with a subgraph: not a SPAN")
    return model


def session(path: Path, providers: list[str]):
    import onnxruntime as ort

    available = set(ort.get_available_providers())
    chosen = [p for p in providers if p in available] or ["CPUExecutionProvider"]
    options = ort.SessionOptions()
    options.log_severity_level = 3
    return ort.InferenceSession(str(path), options, providers=chosen)


def run(sess, image: np.ndarray) -> np.ndarray:
    feed = sess.get_inputs()[0]
    dtype = np.float16 if feed.type == "tensor(float16)" else np.float32
    out = sess.run(None, {feed.name: image[None].astype(dtype)})[0][0]
    return np.clip(out.astype(np.float64), 0.0, 1.0)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a - b) ** 2))
    return 99.0 if mse <= 1e-10 else min(99.0, 10.0 * math.log10(1.0 / mse))


def gaussian(size: int = 11, sigma: float = 1.5) -> np.ndarray:
    x = np.arange(size) - (size - 1) / 2
    w = np.exp(-(x**2) / (2 * sigma**2))
    return w / w.sum()


def blur(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    k = len(w)
    rows = sum(w[i] * x[i : x.shape[0] - k + 1 + i, :] for i in range(k))
    return sum(w[i] * rows[:, i : rows.shape[1] - k + 1 + i] for i in range(k))


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """SSIM of the BT.709 luminance (Gaussian window 11, σ 1.5; Wang et al. 2004).

   Reference definition. Another one exists: 8×8 blocks (tools/bench/quality/measures.py); each threshold was set
   with its own, do not compare them from one tool to the other."""
    luma = np.array([0.2126, 0.7152, 0.0722])[:, None, None]
    x, y = (a * luma).sum(0), (b * luma).sum(0)
    w = gaussian()
    c1, c2 = 0.01**2, 0.03**2
    mx, my = blur(x, w), blur(y, w)
    sxx = blur(x * x, w) - mx * mx
    syy = blur(y * y, w) - my * my
    sxy = blur(x * y, w) - mx * my
    ratio = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2))
    return float(ratio.mean())


def toml_text(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return f"{value:.4f}" if isinstance(value, float) else str(value)
    return '"' + str(value).replace("\\", "\\\\").replace('"', '\\"') + '"'


def write_receipt(path: Path, fields: dict) -> None:
    lines = [
        "# tools/span/quantize_span.py: INT8 SPAN derived from AnimeJaNai's weights (CC BY-NC-SA 4.0).",
        *(f"{key} = {toml_text(value)}" for key, value in fields.items()),
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def to_float16(model: onnx.ModelProto) -> onnx.ModelProto:
    """The model quantised in FP16 outside the integers: input, output, activations, biases and scales (the player
    refuses other I/O; lower/onnx_fp8 reads FP16 scales as FP32)."""
    graph = model.graph
    for i, tensor in enumerate(graph.initializer):
        if tensor.data_type == F32:
            graph.initializer[i].CopyFrom(numpy_helper.from_array(numpy_helper.to_array(tensor).astype(np.float16), tensor.name))
    for value in list(graph.input) + list(graph.output) + list(graph.value_info):
        if value.type.tensor_type.elem_type == F32:
            value.type.tensor_type.elem_type = F16
    for node in graph.node:
        for attribute in node.attribute:
            if node.op_type == "Cast" and attribute.name == "to" and attribute.i == F32:
                attribute.i = F16
            if attribute.type == onnx.AttributeProto.TENSOR and attribute.t.data_type == F32:
                attribute.t.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(attribute.t).astype(np.float16), attribute.t.name))
    return model


def check_int8(model: onnx.ModelProto) -> int:
    """The number of Q/DQ nodes; refusal if there are none or if a QuantizeLinear is not INT8 with a zero zero
    point (the only form lowering folds, lower/int8.h)."""
    zeros = {t.name: t for t in model.graph.initializer}
    nodes = [n for n in model.graph.node if n.op_type in ("QuantizeLinear", "DequantizeLinear")]
    if not nodes:
        fail("onnxruntime placed no Q/DQ node")
    for node in nodes:
        zero = zeros.get(node.input[2]) if len(node.input) >= 3 and node.input[2] else None
        if zero is None or zero.data_type != TensorProto.INT8 or np.any(numpy_helper.to_array(zero)):
            fail(f"{node.name} ({node.op_type}): not symmetric INT8 with a zero point of zero")
    return len(nodes)


def quantize(source32: Path, output: Path, data: np.ndarray, input_name: str, method: str) -> str:
    import onnxruntime
    from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static

    class Reader(CalibrationDataReader):
        def __init__(self) -> None:
            self.items = iter(data[i : i + 1] for i in range(len(data)))

        def get_next(self):
            batch = next(self.items, None)
            return None if batch is None else {input_name: batch}

    quantize_static(
        str(source32), str(output), Reader(), quant_format=QuantFormat.QDQ, op_types_to_quantize=["Conv"],
        per_channel=True, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.Entropy if method == "entropy" else CalibrationMethod.Percentile,
        extra_options={"ActivationSymmetric": True, "WeightSymmetric": True, "QuantizeBias": False})
    return f"onnxruntime {onnxruntime.__version__}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path, help="AnimeJaNai's FP16 SPAN")
    parser.add_argument("--corpus", type=Path, required=True, help="folder of 8-bit SDR anime images")
    parser.add_argument("--out", type=Path, required=True, help="the folder to write the variant and its receipt to")
    parser.add_argument("--method", choices=("entropy", "percentile"), default="entropy", help="calibration (entropy)")
    parser.add_argument("--crop", type=int, default=256, help="side of the calibration crops (256)")
    parser.add_argument("--crops", type=int, default=128, help="number of calibration crops (128)")
    parser.add_argument("--valid-size", default="960x540", help="size of the receipt measurement images (960x540)")
    args = parser.parse_args()

    source = args.model.resolve()
    if not source.is_file():
        fail(f"{source} not found")
    calibration, validation, manifest = corpus(args.corpus)
    source_sha = sha256_file(source)
    stem = f"{source.stem}-int8-{source_sha[:16]}"
    args.out.mkdir(parents=True, exist_ok=True)
    target, receipt = args.out / f"{stem}.onnx", args.out / f"{stem}.toml"
    width, height = (int(v) for v in args.valid_size.lower().split("x"))

    model = onnx.load(str(source))
    if len(model.graph.input) != 1 or len(model.graph.output) != 1:
        fail("a SPAN has one input and one output")
    input_name = model.graph.input[0].name
    print(f"{source.name}: {len(calibration)} calibration images, {len(validation)} measurement images")
    data = crops(calibration, args.crop, args.crops, seed=int(source_sha[:8], 16))
    with tempfile.TemporaryDirectory(prefix="kirari-int8-") as work:
        source32, quantized = Path(work) / "source32.onnx", Path(work) / "int8.onnx"
        onnx.save(to_float32(model), str(source32))
        tool = quantize(source32, quantized, data, input_name, args.method)
        result = to_float16(onnx.load(str(quantized)))
        nodes = check_int8(result)
        onnx.checker.check_model(result)
        onnx.save(result, str(quantized))

        cpu = ["CPUExecutionProvider"]
        reference, candidate = session(source, cpu), session(quantized, cpu)
        scores = []
        for path in validation:
            image = center(load_rgb(path), width, height)
            a, b = run(reference, image), run(candidate, image)
            scores.append((psnr(a, b), ssim(a, b)))
            print(f"  {path.name}: PSNR {scores[-1][0]:.2f} dB, SSIM {scores[-1][1]:.4f}")
        target.write_bytes(quantized.read_bytes())

    psnr_mean = float(np.mean([s[0] for s in scores]))
    write_receipt(
        receipt,
        {
            "format": "kirari-span-int8-v2",
            "source": source.name,
            "source_sha256": source_sha,
            "model_sha256": sha256_file(target),
            "quantizer": tool,
            "method": args.method,
            "qdq_nodes": nodes,
            "calibration_images": len(calibration),
            "calibration_crops": args.crops,
            "calibration_crop": args.crop,
            "corpus_sha256": manifest,
            "validation_images": len(validation),
            "validation_size": f"{width}x{height}",
            "psnr_mean_db": psnr_mean,
            "psnr_worst_db": min(s[0] for s in scores),
            "ssim_worst": min(s[1] for s in scores),
        },
    )
    print(f"mean PSNR {psnr_mean:.2f} dB, worst SSIM {min(s[1] for s in scores):.4f} (no threshold: a speed option)")
    print(f"{target}\nreceipt {receipt}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
