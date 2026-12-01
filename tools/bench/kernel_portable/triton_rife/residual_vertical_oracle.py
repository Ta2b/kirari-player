"""Référence CPU pour F(2,3) vertical et le contrat d'arrondi D1."""

import numpy as np


def transform_weights(weight):
    """OIYX FP16 -> [prise x, phase verticale, K, N] FP16."""
    if weight.shape != (32, 32, 3, 3) or weight.dtype != np.float16:
        raise ValueError("Poids C32 3×3 FP16 requis")
    w0, w1, w2 = weight.astype(np.float32).transpose(2, 3, 1, 0)
    return np.ascontiguousarray(
        np.stack((w0, (w0 + w1 + w2) * .5, (w0 - w1 + w2) * .5, w2), axis=1),
        dtype=np.float16)


def direct(x, weight):
    """Convolution 3×3 indépendante, sans Winograd, somme FP32, halo zéro."""
    h, w, c = x.shape
    pad = np.pad(x.astype(np.float32), ((1, 1), (1, 1), (0, 0)))
    filt = weight.astype(np.float32)
    out = np.zeros((h, w, c), dtype=np.float32)
    for dy in range(3):
        for dx in range(3):
            out += pad[dy:dy+h, dx:dx+w] @ filt[:, :, dy, dx].T
    return out


def vertical(x, u):
    """Simulation courte des adresses et frontières FP16 du candidat."""
    h, w, c = x.shape
    hp = h + h % 2
    pad = np.pad(x.astype(np.float32), ((1, 1 + hp - h), (1, 1), (0, 0)))
    m = np.zeros((4, hp // 2, w, c), dtype=np.float32)
    for dx in range(3):
        d0, d1, d2, d3 = [pad[i:i+hp:2, dx:dx+w] for i in range(4)]
        for t, v in enumerate((d0-d2, d1+d2, d2-d1, d1-d3)):
            m[t] += v.astype(np.float16).astype(np.float32) @ u[dx, t].astype(np.float32)
    result = np.empty((hp, w, c), dtype=np.float32)
    result[0::2] = m[0] + m[1] + m[2]
    result[1::2] = m[1] - m[2] - m[3]
    return result[:h]


def epilogue(x, conv, bias, slope):
    rounded = np.clip(conv + bias, -65504., 65504.).astype(np.float16).astype(np.float32)
    summed = rounded + x.astype(np.float32)
    return np.clip(np.where(summed < 0., summed * slope, summed), -65504., 65504.).astype(np.float16)


def ort_states(x, params):
    """Convolution directe ORT CPU FP32, puis contrat résidu FP16 du lecteur.

    Les poids fournis sont ceux déjà repliés en FP16 (beta inclus), et le
    biais reste FP32. L'oracle isole donc l'erreur du changement d'algorithme.
    Aucun moteur GPU, aucun résultat du candidat en entrée de l'oracle.
    """
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto as tp, helper as h, numpy_helper as nh

    height, width, channels = x.shape
    shape = [1, channels, height, width]
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    for weight, bias, slope in params:
        graph = h.make_graph([
            h.make_node("Conv", ["x", "w"], ["y"], pads=[1, 1, 1, 1], kernel_shape=[3, 3]),
        ], "rife_residu_fp32", [h.make_tensor_value_info("x", tp.FLOAT, shape)],
            [h.make_tensor_value_info("y", tp.FLOAT, shape)],
            [nh.from_array(weight.astype(np.float32), name="w")])
        model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=9)
        session = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
        conv = session.run(["y"], {"x": np.ascontiguousarray(x.transpose(2, 0, 1)[None], dtype=np.float32)})[0]
        x = epilogue(x, conv[0].transpose(1, 2, 0), bias, slope)
        yield np.ascontiguousarray(x)
