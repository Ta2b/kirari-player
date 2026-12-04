#!/usr/bin/env python3
"""SPAN en INT8 pour le cran Performance sous Vulkan : nœuds Q/DQ INT8 symétriques posés par onnxruntime
(quantize_static, poids par canal, activations par tenseur), calibrés sur des images d'anime.

L'INT8 est une option de vitesse : le reçu note le PSNR et le SSIM contre le modèle d'origine, sans seuil
(le cran Équilibre garde le FP16). Le lecteur prend la variante sous Vulkan, là où l'INT8 a un noyau rapide
(produits dot4 ou tuiles INT8, gpu/vulkan/backend/device/family.h), quand le reçu nomme le SHA-256 de ce
SPAN (app/play/engines/span_variants.h) ; l'abaissement plie les Q/DQ dans les Conv (lower/onnx_fp8.h).

Le corpus : des images SDR 8 bits d'anime, tirées de vos vidéos, par exemple
    ffmpeg -i episode.mkv -vf "select=not(mod(n\\,480))" -fps_mode vfr corpus/ep01_%04d.png
Il ne doit contenir aucune sortie de RTX HDR, TrueHDR ou RTX Video (licence NVIDIA : pas d'entraînement ni
de réglage sur leurs sorties). Le script refuse les fichiers dont le chemin le laisse croire et toute image
de plus de 8 bits par canal. Un cinquième des images (choisies par leur SHA-256) sert à la mesure du reçu,
jamais à la calibration : il en faut 40 au moins.

Le modèle INT8 est dérivé des poids d'AnimeJaNai (CC BY-NC-SA 4.0) : il se partage aux mêmes conditions,
sans usage commercial et avec l'attribution (THIRD_PARTY_NOTICES.md).

    pip install onnx onnxruntime numpy pillow
    python -I tools/span/quantize_span.py 2x_AnimeJaNai_HD_V3_….onnx --corpus images/ --out modeles/

Écrit dans --out « <nom>-int8-<16 premiers chiffres du SHA-256 du modèle>.onnx » et son reçu « .toml ».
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

MIN_CORPUS, MIN_VALIDATION = 40, 8  # B46-10 : deux images ne montrent pas les scènes à risque
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
HDR_SUFFIXES = {".exr", ".hdr", ".jxr", ".avif", ".heic", ".heif", ".tif", ".tiff"}
NVIDIA_OUTPUTS = re.compile(r"rtx[ _.-]?(hdr|vsr|video)|true[ _.-]?hdr|nvidia[ _.-]?(hdr|vsr)", re.IGNORECASE)
F32, F16 = TensorProto.FLOAT, TensorProto.FLOAT16


def fail(message: str) -> None:
    sys.exit(f"quantize_span : {message}")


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
    """Images de calibration et de validation, et le condensé du corpus pour le reçu."""
    images = []
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        relative = path.relative_to(folder).as_posix()
        if NVIDIA_OUTPUTS.search(relative):
            fail(f"{relative} : sortie de RTX HDR, TrueHDR ou RTX Video ? Retirez-la du corpus (licence NVIDIA)")
        suffix = path.suffix.lower()
        if suffix in HDR_SUFFIXES:
            fail(f"{relative} : format HDR ou à plus de 8 bits refusé, convertissez en PNG 8 bits")
        if suffix not in IMAGE_SUFFIXES:
            continue
        if suffix == ".png" and png_bit_depth(path) > 8:
            fail(f"{relative} : PNG de plus de 8 bits par canal refusé (SPAN lit des images SDR)")
        images.append((sha256_file(path), path))
    images.sort()
    if len(images) < MIN_CORPUS:
        fail(f"{folder} : {len(images)} images, {MIN_CORPUS} au moins ({MIN_CORPUS - MIN_VALIDATION} de calibration, "
             f"{MIN_VALIDATION} de validation)")
    calibration = [p for i, (_, p) in enumerate(images) if i % 5 != 4]
    validation = [p for i, (_, p) in enumerate(images) if i % 5 == 4]
    manifest = hashlib.sha256("\n".join(sha for sha, _ in images).encode()).hexdigest()
    return calibration, validation, manifest


def load_rgb(path: Path) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return rgb.transpose(2, 0, 1)  # CHW, comme l'ingestion du lecteur


def crops(images: list[Path], size: int, count: int, seed: int) -> np.ndarray:
    """count découpes size × size tirées au hasard (graine fixe), réparties sur les images."""
    rng = np.random.default_rng(seed)
    out = np.empty((count, 3, size, size), dtype=np.float32)
    for i in range(count):
        image = load_rgb(images[i % len(images)])
        _, h, w = image.shape
        if h < size or w < size:
            fail(f"{images[i % len(images)]} : {w}x{h}, plus petit que la découpe {size}")
        y = int(rng.integers(0, h - size + 1))
        x = int(rng.integers(0, w - size + 1))
        out[i] = image[:, y : y + size, x : x + size]
    return out


def centre(image: np.ndarray, width: int, height: int) -> np.ndarray:
    _, h, w = image.shape
    width, height = min(width, w), min(height, h)
    y, x = (h - height) // 2, (w - width) // 2
    return image[:, y : y + height, x : x + width]


def to_float32(model: onnx.ModelProto) -> onnx.ModelProto:
    """Le modèle FP16 en FP32 : onnxruntime calibre et quantifie en FP32."""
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
                fail(f"nœud {node.name} ({node.op_type}) à sous-graphe : pas un SPAN")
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
    """SSIM de la luminance BT.709 (fenêtre gaussienne 11, σ 1,5 ; Wang et al. 2004).

   Définition de référence. Quatre définitions coexistent (B46-09) : blocs 8×8 (mesures.py, interp_fp8.py), gaussien 11 σ 1,5 (quantize_span.py), 7×7 uniforme par canal (commun.py) ; chaque seuil a été fixé avec la sienne, ne pas les comparer d'un outil à l'autre."""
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
        "# tools/span/quantize_span.py : SPAN INT8 dérivé des poids d'AnimeJaNai (CC BY-NC-SA 4.0).",
        *(f"{key} = {toml_text(value)}" for key, value in fields.items()),
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def to_float16(model: onnx.ModelProto) -> onnx.ModelProto:
    """Le modèle quantifié en FP16 hors des entiers : entrée, sortie, activations, biais et échelles (le lecteur
    refuse d'autres E/S ; lower/onnx_fp8 lit les échelles FP16 comme FP32)."""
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
    """Le nombre de nœuds Q/DQ ; refus s'il n'y en a pas ou si un QuantizeLinear n'est pas en INT8 à zéro nul
    (la seule forme que l'abaissement plie, lower/int8.h)."""
    zeros = {t.name: t for t in model.graph.initializer}
    nodes = [n for n in model.graph.node if n.op_type in ("QuantizeLinear", "DequantizeLinear")]
    if not nodes:
        fail("onnxruntime n'a posé aucun nœud Q/DQ")
    for node in nodes:
        zero = zeros.get(node.input[2]) if len(node.input) >= 3 and node.input[2] else None
        if zero is None or zero.data_type != TensorProto.INT8 or np.any(numpy_helper.to_array(zero)):
            fail(f"{node.name} ({node.op_type}) : pas de l'INT8 symétrique à zéro nul")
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
    parser.add_argument("model", type=Path, help="le SPAN FP16 d'AnimeJaNai")
    parser.add_argument("--corpus", type=Path, required=True, help="dossier d'images SDR 8 bits d'anime")
    parser.add_argument("--out", type=Path, required=True, help="le dossier où écrire la variante et son reçu")
    parser.add_argument("--method", choices=("entropy", "percentile"), default="entropy", help="calibration (entropy)")
    parser.add_argument("--crop", type=int, default=256, help="côté des découpes de calibration (256)")
    parser.add_argument("--crops", type=int, default=128, help="nombre de découpes de calibration (128)")
    parser.add_argument("--valid-size", default="960x540", help="taille des images de la mesure du reçu (960x540)")
    args = parser.parse_args()

    source = args.model.resolve()
    if not source.is_file():
        fail(f"{source} introuvable")
    calibration, validation, manifest = corpus(args.corpus)
    source_sha = sha256_file(source)
    stem = f"{source.stem}-int8-{source_sha[:16]}"
    args.out.mkdir(parents=True, exist_ok=True)
    target, receipt = args.out / f"{stem}.onnx", args.out / f"{stem}.toml"
    width, height = (int(v) for v in args.valid_size.lower().split("x"))

    model = onnx.load(str(source))
    if len(model.graph.input) != 1 or len(model.graph.output) != 1:
        fail("un SPAN a une entrée et une sortie")
    input_name = model.graph.input[0].name
    print(f"{source.name} : {len(calibration)} images de calibration, {len(validation)} de mesure")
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
            image = centre(load_rgb(path), width, height)
            a, b = run(reference, image), run(candidate, image)
            scores.append((psnr(a, b), ssim(a, b)))
            print(f"  {path.name} : PSNR {scores[-1][0]:.2f} dB, SSIM {scores[-1][1]:.4f}")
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
    print(f"PSNR moyen {psnr_mean:.2f} dB, pire SSIM {min(s[1] for s in scores):.4f} (sans seuil : option de vitesse)")
    print(f"{target}\nreçu {receipt}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
