"""Oracle CPU isolé sur le vrai head1; transfert par pipe sans données dupliquées."""
import argparse
from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import TensorProto as T, helper, numpy_helper
import onnxruntime as ort


def pack(w):
    # [64, Cin, 3, 3] vers les fragments B CT64 du noyau Kirari.
    n, c, _, _ = w.shape
    assert n == 64 and c % 16 == 0
    a = w.reshape(n, c, 9).view(np.uint16)
    out = []
    for tap in range(9):
        for k in range(c // 16):
            for pair in range(4):
                for lane in range(32):
                    for j in range(2):
                        o, z = (2 * pair + j) * 8 + lane // 4, k * 16 + 2 * (lane % 4)
                        for dz in (0, 8):
                            out.append(int(a[o, z + dz, tap]) | (int(a[o, z + dz + 1, tap]) << 16))
    return np.asarray(out, dtype='<u4')


def prelu(x, a):
    x = x.astype(np.float32)
    return np.where(x < 0, x * a, x).astype(np.float16)


def conv(x, w, b):
    # Oracle noyau indépendant FP32, avec quantification des poids et frontières
    # d'arrondi FP16 du chemin natif; pas une seconde implémentation CUDA.
    h, width = x.shape[2:]
    g = helper.make_graph([helper.make_node('Conv', ['x', 'w', 'b'], ['y'], pads=[1, 1, 1, 1])],
        'oracle', [helper.make_tensor_value_info('x', T.FLOAT, list(x.shape))],
        [helper.make_tensor_value_info('y', T.FLOAT, [1, 64, h, width])],
        [numpy_helper.from_array(w.astype(np.float32), 'w'), numpy_helper.from_array(b, 'b')])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid('', 18)]); m.ir_version = 10
    opts = ort.SessionOptions(); opts.intra_op_num_threads = 4; opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(m.SerializeToString(), sess_options=opts, providers=['CPUExecutionProvider'])
    assert sess.get_providers() == ['CPUExecutionProvider']
    y = sess.run(None, {'x': x.astype(np.float32)})[0]
    assert np.isfinite(y).all()
    return np.clip(y, -65504, 65504).astype(np.float16)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('oracle', type=Path)
    p.add_argument('--odd', action='store_true')
    p.add_argument('--preflight', action='store_true')
    args = p.parse_args()
    m = onnx.load(args.oracle / 'gridnet.onnx')
    init = {x.name: numpy_helper.to_array(x) for x in m.graph.initializer}
    nodes = {n.name: n for n in m.graph.node}
    for n in m.graph.node:
        if n.op_type == 'Constant':
            for a in n.attribute:
                if a.name == 'value':
                    init[n.output[0]] = numpy_helper.to_array(a.t)
    assert list(nodes['/Concat_1'].input) == ['/Slice_2_output_0', '/Slice_3_output_0']
    for j in (0, 1):
        n = nodes[f'/Slice_{j+2}']
        assert n.input[0] == f'warped{j}_1'
        start, end, axes, steps = (int(init[z].item()) for z in n.input[1:])
        assert start == 3 and end >= 67 and axes == 1 and steps == 1
    base = 'residual_model_head1'
    slopes = []
    for i in (0, 2):
        n = nodes[f'/fusionnet/{base}/{base}.{i}/Mul']
        slopes.append(float(next(init[x].item() for x in n.input if x in init and init[x].size == 1)))
    w1, w2 = (np.asarray(init[f'gmfss.fusionnet.{base}.{i}.weight'], dtype=np.float16) for i in (1, 3))
    b1, b2 = (np.asarray(init[f'gmfss.fusionnet.{base}.{i}.bias'], dtype=np.float32) for i in (1, 3))
    assert w1.shape == (64, 128, 3, 3) and w2.shape == (64, 64, 3, 3)
    h, width = 576, 960
    for j in (0, 1):
        assert (args.oracle / 'inputs' / f'warped{j}_1.f16').stat().st_size == 67*h*width*2
    print(f'head1.1 {w1.shape} head1.3 {w2.shape} slopes={slopes} inputs 2x67x{h}x{width}', file=sys.stderr)
    if args.preflight:
        return
    parts = []
    for j in (0, 1):
        x = np.memmap(args.oracle / 'inputs' / f'warped{j}_1.f16', dtype=np.float16,
                      mode='r', shape=(1, 67, h, width))[:, 3:]
        parts.append(x[:, :, 3:16, 5:24] if args.odd else x)
    x = np.concatenate(parts, axis=1)
    assert np.isfinite(x).all()
    y1 = prelu(conv(prelu(x, slopes[0]), w1, b1), slopes[1])
    y2 = conv(y1, w2, b2)
    dest = sys.stdout.buffer
    def send(a):
        dest.write(memoryview(np.ascontiguousarray(a)).cast('B'))
    send(np.asarray(x.shape[2:], dtype='<i4')); send(np.asarray(slopes, dtype='<f4'))
    send(pack(w1)); send(b1); send(pack(w2)); send(b2)
    for a in (x, y1, y2):
        send(a.transpose(0, 2, 3, 1))


if __name__ == '__main__':
    main()
