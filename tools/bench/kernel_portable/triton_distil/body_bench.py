"""Compile le bloc B0 DistilDRBA ou vérifie ses états sur les captures du graphe officiel."""

import argparse
from dataclasses import dataclass
from pathlib import Path
import struct

import numpy as np
import triton

from body import drba_body_conv, drba_body_up


@dataclass(frozen=True)
class Layer:
    label: str
    h: int
    w: int
    cin: int
    cout: int
    stride: int = 1
    planar: bool = False
    residual: bool = False
    up: bool = False
    bm: int = 32
    bn: int = 32
    bk: int = 32

    @property
    def spatial(self):
        if self.up:
            return 2 * self.h, 2 * self.w
        return triton.cdiv(self.h, self.stride), triton.cdiv(self.w, self.stride)

    @property
    def output_shape(self):
        h, w = self.spatial
        return (self.cout, h, w) if self.up else (h, w, self.cout)

    @property
    def grid(self):
        h, w = (self.h, self.w) if self.up else self.spatial
        return triton.cdiv(h * w, self.bm), triton.cdiv(self.cout, self.bn), 4 if self.up else 1

    @property
    def kernel(self):
        return drba_body_up if self.up else drba_body_conv

    @property
    def constants(self):
        values = dict(H=self.h, W=self.w, CIN=self.cin, COUT=self.cout, BM=self.bm, BN=self.bn, BK=self.bk)
        if not self.up:
            values.update(STRIDE=self.stride, PLANAR=self.planar, RESIDUAL=self.residual)
        return values


def block_layers(prefix, h, w, channels, middle, hidden):
    ingress = Layer(f"{prefix}_down0", h, w, channels, middle, stride=2, planar=True)
    second = Layer(f"{prefix}_down1", *ingress.spatial, middle, hidden, stride=2)
    body = Layer(f"{prefix}_residual", *second.spatial, hidden, hidden, residual=True)
    up = Layer(f"{prefix}_up", *second.spatial, hidden, 52, up=True)
    return [ingress, second, *([body] * 8), up]


def blocks_for(height, width):
    return (
        block_layers("b0", height // 16, width // 16, 58, 96, 192),
        block_layers("b1", height // 8, width // 8, 109, 64, 128),
        block_layers("b2", height // 4, width // 4, 109, 48, 96),
    )


BLOCKS = blocks_for(1088, 1920)
B0 = BLOCKS[0]
OPTIONS = dict(num_warps=4, enable_fp_fusion=False)


def layer_weights(weights, bias, beta, layer):
    kp = triton.cdiv(layer.cin, layer.bk) * layer.bk
    npad = triton.cdiv(layer.cout, layer.bn) * layer.bn
    if layer.up:
        packed = np.zeros((4, 4, kp, npad), dtype="<f2")
        for phase in range(4):
            py, px = divmod(phase, 2)
            for tap in range(4):
                dy, dx = divmod(tap, 2)
                packed[phase, tap, :layer.cin, :layer.cout] = (
                    weights[:, 3 - py - 2 * dy, 3 - px - 2 * dx, :].T)
    else:
        packed = np.zeros((9, kp, npad), dtype="<f2")
        packed[:, :layer.cin, :layer.cout] = weights.reshape(layer.cout, 9, layer.cin).transpose(1, 2, 0)
    return (packed, np.pad(bias, (0, npad - layer.cout)),
            np.pad(beta, (0, npad - layer.cout)).astype("<f2"))


def read_recipe(path, layers=B0):
    """Lit la recette B0 validée par l'extracteur ONNX du banc natif."""
    with path.open("rb") as stream:
        header = stream.read(12)
        if header != struct.pack("<8sI", b"DRBAC192", len(layers)):
            raise ValueError(f"Recette B0 inattendue dans {path}")
        for layer in layers:
            cin, cout, stride, up, residual, slope = struct.unpack("<5if", stream.read(24))
            if ((cin, cout, stride, up, residual) !=
                    (layer.cin, layer.cout, 2 if layer.up else layer.stride, layer.up, layer.residual) or
                    slope != (0 if up else np.float32(0.2))):
                raise ValueError(f"Forme de poids incompatible avec {layer.label}")
            kernel = 4 if up else 3
            weights = np.fromfile(stream, "<f4", cout * kernel * kernel * cin).reshape(cout, kernel, kernel, cin)
            bias = np.fromfile(stream, "<f4", cout).reshape(cout)
            beta = np.fromfile(stream, "<f4", cout).reshape(cout) if residual else np.zeros(cout, dtype="<f4")
            yield layer_weights(weights, bias, beta, layer)
        if stream.read(1):
            raise ValueError(f"Octets inattendus à la fin de {path}")


def read_model(path, layers, batch=1):
    """Vérifie le sous-graphe d'un bloc puis range ses poids dans la même disposition que B0."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    graph = onnx.load(path, load_external_data=False).graph
    if len(graph.input) != 1 or len(graph.output) != 1:
        raise ValueError("Le bloc DistilDRBA doit avoir une entrée et une sortie")
    for value, shape, infer_shape in (
        (graph.input[0], (batch, layers[0].cin, layers[0].h, layers[0].w), False),
        (graph.output[0], (batch, *layers[-1].output_shape), True),
    ):
        dtype = value.type.tensor_type
        dimensions = tuple(d.dim_value for d in dtype.shape.dim)
        if (dtype.elem_type != TensorProto.FLOAT16 or
                (dimensions != shape and (not infer_shape or dimensions))):
            raise ValueError(f"Forme ou précision inattendue pour {value.name}")
    constants = {tensor.name: numpy_helper.to_array(tensor) for tensor in graph.initializer}
    current = graph.input[0].name
    nodes = iter(graph.node)

    def require(kind):
        node = next(nodes, None)
        if node is None or node.op_type != kind or node.domain not in ("", "ai.onnx") or len(node.output) != 1:
            raise ValueError(f"Nœud {kind} attendu dans {path.name}")
        return node

    for layer in layers:
        convolution = require("ConvTranspose" if layer.up else "Conv")
        if len(convolution.input) != 3 or convolution.input[0] != current:
            raise ValueError("Entrée de convolution inattendue")
        attributes = {x.name: helper.get_attribute_value(x) for x in convolution.attribute}
        kernel = 4 if layer.up else 3
        stride = 2 if layer.up else layer.stride
        if (attributes.get("kernel_shape") != [kernel, kernel] or attributes.get("pads") != [1] * 4 or
                attributes.get("strides") != [stride, stride] or attributes.get("dilations", [1, 1]) != [1, 1] or
                attributes.get("group", 1) != 1 or attributes.get("auto_pad", b"NOTSET") != b"NOTSET" or
                attributes.get("output_padding", [0, 0]) != [0, 0] or "output_shape" in attributes):
            raise ValueError(f"Attribut de convolution inattendu dans {convolution.name}")
        weight = constants[convolution.input[1]]
        bias = constants[convolution.input[2]]
        channels = (layer.cin, layer.cout) if layer.up else (layer.cout, layer.cin)
        if (weight.shape != (*channels, kernel, kernel) or bias.shape != (layer.cout,) or
                weight.dtype != np.float16 or bias.dtype != np.float16):
            raise ValueError(f"Poids ou biais incompatibles avec {convolution.name}")
        weight = weight.transpose(1, 2, 3, 0) if layer.up else weight.transpose(0, 2, 3, 1)
        beta = np.zeros(layer.cout, dtype=np.float16)
        state = convolution.output[0]
        if layer.residual:
            multiply = require("Mul")
            if len(multiply.input) != 2 or list(multiply.input).count(state) != 1:
                raise ValueError("Multiplication du résidu inattendue")
            scale = constants[next(name for name in multiply.input if name != state)]
            if scale.shape != (1, layer.cout, 1, 1) or scale.dtype != np.float16:
                raise ValueError("Forme du facteur résiduel inattendue")
            beta = scale.reshape(layer.cout)
            add = require("Add")
            if len(add.input) != 2 or set(add.input) != {current, multiply.output[0]}:
                raise ValueError("Raccord du résidu inattendu")
            state = add.output[0]
        if not layer.up:
            activation = require("LeakyRelu")
            alpha = next((x.f for x in activation.attribute if x.name == "alpha"), None)
            if list(activation.input) != [state] or alpha != np.float32(0.2):
                raise ValueError("Activation inattendue")
            state = activation.output[0]
        current = state
        yield layer_weights(weight, bias.astype("<f4"), beta, layer)
    if current != graph.output[0].name or next(nodes, None) is not None:
        raise ValueError("Sortie ou fin de bloc inattendue")


def compile_kernel(kernel, constants, architecture):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    backend, arch, extension = {"sm89": ("cuda", 89, "cubin"), "gfx1152": ("hip", "gfx1152", "hsaco")}[architecture]
    signature = {name: "constexpr" if name in constants else "*fp32" if name == "Bias" else "*fp16"
                 for name in kernel.arg_names}
    alignment = {(i,): [["tt.divisibility", 16]] for i, name in enumerate(signature) if name not in constants}
    source = ASTSource(kernel, signature, constexprs=constants, attrs=alignment)
    compiled = triton.compile(source, target=GPUTarget(backend, arch, 32), options=OPTIONS)
    if compiled.metadata.global_scratch_size or compiled.metadata.profile_scratch_size:
        raise ValueError(f"Allocation implicite du noyau {kernel.__name__}")
    return compiled, extension


def aot(destination, architecture, layers=B0):
    destination.mkdir(parents=True, exist_ok=True)
    for layer in dict.fromkeys(layers):
        compiled, extension = compile_kernel(layer.kernel, layer.constants, architecture)
        isa = compiled.asm["ptx" if extension == "cubin" else "amdgcn"]
        if ("mma.sync" if extension == "cubin" else "v_wmma_") not in isa:
            raise ValueError(f"Instructions matricielles absentes du noyau {layer.label}")
        (destination / f"{layer.label}.{extension}").write_bytes(compiled.asm[extension])
        print(layer.label, compiled.name, layer.grid, compiled.metadata.num_warps * compiled.metadata.warp_size,
              compiled.metadata.shared)


def block_oracle(model, layers):
    import onnx
    from onnx import TensorProto, helper
    import onnxruntime as ort

    graph = onnx.load(model)
    nodes = [node.output[0] for node in graph.graph.node if node.op_type == "LeakyRelu"]
    if len(nodes) + 1 != len(layers) or len(graph.graph.output) != 1:
        raise ValueError("Nombre inattendu d'états intermédiaires du bloc")
    nodes.append(graph.graph.output[0].name)
    del graph.graph.output[:]
    for layer, name in zip(layers, nodes, strict=True):
        graph.graph.output.append(helper.make_tensor_value_info(
            name, TensorProto.FLOAT16, [1, layer.cout, *layer.spatial]))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(graph.SerializeToString(), options, providers=["CPUExecutionProvider"])

    def execute(x):
        return [value[0] for value in session.run(nodes, {session.get_inputs()[0].name: x})]
    return execute


def oracles(model, directory):
    execute = block_oracle(model, B0)
    cases = []
    for path in sorted(directory.glob("*-x.f16")):
        x = np.fromfile(path, "<f2").reshape(1, 58, 68, 120)
        expected = execute(x)
        # Le témoin final vient du réseau complet, les états du sous-graphe CPU.
        name = path.name.removesuffix("-x.f16")
        expected[-1] = np.fromfile(directory / f"{name}-y.f16", "<f2").reshape(B0[-1].output_shape)
        cases.append((name, x, expected))
    if not cases:
        raise ValueError("Aucune capture B0")
    return cases


def snr(actual, expected):
    reference = expected.astype(np.float64)
    delta = actual.astype(np.float64) - reference
    signal = np.square(reference).sum()
    noise = np.square(delta).sum()
    return 10 * np.log10(signal / noise) if noise else float("inf")


def upload_block(layers, weights, x):
    from functools import partial
    import torch

    down0 = torch.empty(layers[0].output_shape, device="cuda", dtype=torch.float16)
    a = torch.empty(layers[1].output_shape, device="cuda", dtype=torch.float16)
    b = torch.empty_like(a)
    y = torch.empty(layers[-1].output_shape, device="cuda", dtype=torch.float16)
    outputs = [down0, a, *([b, a] * 4), y]
    operations = []
    for layer, source, out, (w, bias, beta) in zip(layers, [x, *outputs[:-1]], outputs, weights, strict=True):
        operands = (w, bias) if layer.up else (w, bias, beta)
        gpu_weights = [torch.as_tensor(weight, device="cuda") for weight in operands]
        operations.append(partial(layer.kernel[layer.grid], source, *gpu_weights, out,
                                  **layer.constants, **OPTIONS))
    return outputs, operations


def check_block(layers, operations, outputs, outputs_ref, flow_scale=16, residual_states=None):
    for index, (layer, op, out, expected) in enumerate(zip(layers, operations, outputs, outputs_ref, strict=True)):
        op()
        value = out.cpu().numpy()
        value = value if layer.up else value.transpose(2, 0, 1)
        if residual_states is not None and layer.residual:
            residual_states.append(value)
        if not np.isfinite(value).all() or not np.isfinite(expected).all():
            raise ValueError(f"{layer.label} {index} · activation non finie")
        quality = snr(value, expected)
        if layer.up:
            flow_quality = snr(value[:16], expected[:16])
            delta = (value[:16].astype(np.float32) - expected[:16].astype(np.float32)) * flow_scale
            rms = np.sqrt(np.mean(np.square(delta), dtype=np.float64))
            largest = np.max(np.abs(delta))
            print(f"  {layer.label} · {quality:.2f} dB · flot {flow_quality:.2f} dB "
                  f"· RMS {rms:.6f} px · écart max {largest:.6f} px", flush=True)
            if flow_quality < 45 and (rms > 1 / 1024 or largest > 1 / 64):
                raise ValueError(f"{layer.label} · flot hors tolérance")
        else:
            print(f"  {layer.label} {index} · {quality:.2f} dB", flush=True)
        if quality < 45:
            raise ValueError(f"{layer.label} {index} · activation hors tolérance")


def qualify(args):
    import torch
    from bench import capture, essai_exclusif, measure

    cases = oracles(args.model, args.fixtures)
    weights = list(read_recipe(args.recipe))
    with essai_exclusif():
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            x = torch.empty((58, 68, 120), device="cuda", dtype=torch.float16)
            outputs, operations = upload_block(B0, weights, x)

            def execute():
                for op in operations:
                    op()

            for name, x_ref, outputs_ref in cases:
                x.copy_(torch.as_tensor(x_ref[0]))
                print(name, flush=True)
                check_block(B0, operations, outputs, outputs_ref)
                if args.temps:
                    graph = capture(stream, execute)
                    median, p95 = np.percentile([v for _ in range(4) for v in measure(stream, graph)], (50, 95))
                    print(f"  B0 · {median:.2f} µs de médiane · p95 {p95:.2f} µs", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="operation", required=True)
    build = subparsers.add_parser("aot")
    build.add_argument("architecture", choices=("sm89", "gfx1152"))
    build.add_argument("destination", type=Path)
    build.add_argument("--bloc", type=int, choices=(0, 1, 2), default=0)
    test = subparsers.add_parser("qualifier")
    test.add_argument("recipe", type=Path)
    test.add_argument("model", type=Path)
    test.add_argument("fixtures", type=Path)
    test.add_argument("--temps", action="store_true")
    args = parser.parse_args()
    if args.operation == "aot":
        aot(args.destination, args.architecture, BLOCKS[args.bloc])
    else:
        qualify(args)
