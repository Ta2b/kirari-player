"""Poids attestés, oracle FP32 ORT et conventions HWC de la tête seule."""

from copy import deepcopy

import numpy as np

CENTER = (0, 1, 2, 9, 10, 11, 12)
SUPPORT = tuple(c for c in range(25) if c not in CENTER)


def check_shared(x):
    if x.ndim != 4 or x.shape[:2] != (6, 25) or x.dtype != np.float16:
        raise ValueError("entrée FP16 [6,25,H,W] attendue")
    for k in range(1, 6):
        for c in CENTER:
            if not np.array_equal(x[k, c].view(np.uint16), x[0, c].view(np.uint16)):
                return False
    return True


def pad_input(x):
    y = np.zeros((6, *x.shape[2:], 32), np.float16)
    y[..., :25] = x.transpose(0, 2, 3, 1)
    return y


def packing(weight, channels, padded):
    # Chaque prise spatiale est suivie des seuls canaux de cette partition.
    raw = np.ascontiguousarray(weight[:, channels].transpose(2, 3, 1, 0).reshape(-1, 32))
    result = np.zeros((padded, 32), dtype=np.float16)
    result[:len(raw)] = raw
    return result


def prepare(weights, biases):
    return (packing(weights[0], tuple(range(25)), 256), packing(weights[0], CENTER, 64),
            packing(weights[0], SUPPORT, 192),
            np.ascontiguousarray(weights[1].transpose(2, 3, 1, 0).reshape(9, 32, 32)),
            np.ascontiguousarray(weights[2].transpose(2, 3, 1, 0).reshape(9, 32), dtype=np.float32),
            *(np.ascontiguousarray(b, dtype=np.float32) for b in biases))


def load_model(path):
    import onnx
    from onnx import numpy_helper
    model = onnx.load(path)
    ops = model.graph.node
    if [n.op_type for n in ops] != ["Conv", "LeakyRelu", "Conv", "LeakyRelu", "Conv"]:
        raise ValueError("graphe de confiance inattendu")
    init = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
    weights, biases, slopes = [], [], []
    for i, (co, ci) in zip((0, 2, 4), ((32, 25), (32, 32), (1, 32))):
        op = ops[i]
        w, b = [init[n] for n in op.input[1:]]
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in op.attribute}
        if w.shape != (co, ci, 3, 3) or b.shape != (co,) or w.dtype != np.float16 or b.dtype != np.float16:
            raise ValueError("poids/biais FP16 OIHW inattendus")
        if (attrs.get("group", 1) != 1 or attrs.get("kernel_shape") != [3, 3]
                or attrs.get("pads") != [1] * 4 or attrs.get("strides") != [1, 1]
                or attrs.get("dilations") != [1, 1]):
            raise ValueError("convolution non standard")
        weights.append(w.copy())
        biases.append(b.astype(np.float32))
        if i != 4:
            slope = next(a.f for a in ops[i + 1].attribute if a.name == "alpha")
            slopes.append(slope)
    if slopes[0] != slopes[1] or not np.isclose(slopes[0], .2):
        raise ValueError("pente différente par couche")
    return model, weights, biases, slopes[0]


def ort_fp32(model, x):
    """Graphe ONNX d'origine, mêmes poids exacts élevés en FP32, aucun arrondi intermédiaire."""
    import onnx
    from onnx import numpy_helper
    import onnxruntime as ort
    m = deepcopy(model)
    fp32 = onnx.TensorProto.FLOAT
    for tensor in m.graph.initializer:
        value = numpy_helper.to_array(tensor)
        tensor.CopyFrom(numpy_helper.from_array(value.astype(np.float32), tensor.name))
    # La taille de l'entrée est seule déclarée ; effacer les formes inférées du graphe statique.
    del m.graph.value_info[:]
    for io, shape in ((m.graph.input[0], x.shape), (m.graph.output[0], (6, 1, *x.shape[2:]))):
        io.type.tensor_type.elem_type = fp32
        io.type.tensor_type.shape.ClearField("dim")
        for dim in shape:
            io.type.tensor_type.shape.dim.add().dim_value = dim
    onnx.checker.check_model(m)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    sess = ort.InferenceSession(m.SerializeToString(), options, providers=["CPUExecutionProvider"])
    if sess.get_providers() != ["CPUExecutionProvider"]:
        raise RuntimeError("oracle non CPU")
    return sess.run(None, {m.graph.input[0].name: x.astype(np.float32)})[0]


def cpu_staged(x, weights, biases, alpha):
    """Oracle du test minuscule avec arrondis natifs FP16 après biais puis activation."""
    y = x
    for i, (w, b) in enumerate(zip(weights, biases)):
        pad = np.pad(y.astype(np.float32), ((0, 0), (0, 0), (1, 1), (1, 1)))
        h, width = y.shape[-2:]
        total = np.broadcast_to(b[None, :, None, None], (6, len(b), h, width)).copy()
        for ty in range(3):
            for tx in range(3):
                total += np.einsum("bcxy,oc->boxy", pad[:, :, ty:ty+h, tx:tx+width],
                                   w[:, :, ty, tx].astype(np.float32), optimize=False)
        y = total.astype(np.float16)
        if i != 2:
            y = np.where(y < 0, y.astype(np.float32) * alpha, y).astype(np.float16)
    return y
