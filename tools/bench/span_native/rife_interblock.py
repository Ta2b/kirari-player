"""CPU-only spike: fuse adjacent real RIFE 4.25 convolution blocks and the native glue.

Inputs are the existing X_k, earlier Y_i, the two padded RGB sources, their independently cached
encodings and a scalar time. Outputs include both Y_k and Y_(k+1), because later glue consumes both.
The native glue samples only the four full-resolution taps of the next block's downsampling.
No model file in the player's cache is modified, no GPU provider is requested.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import helper as h, numpy_helper, TensorProto as T
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'qualite'))
from modeles import pad
from sources import frames
from fp32 import promote


SCALE = (8, 8, 4, 2, 1)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def shape(k, height, width, y=False):
    d = SCALE[k] * (2 if y else 1)
    return [1, 52 if y else (15 if k == 0 else 28), height // d, width // d]


def points(n, d):
    return np.arange(n, dtype=np.float32) if d == 1 else (
        d * (np.arange(2 * n // d) // 2) + d // 2 - 1 + np.arange(2 * n // d) % 2
    ).astype(np.float32)


class Graph:
    def __init__(self):
        self.nodes = []
        self.consts = []
        self.serial = 0

    def name(self, label):
        self.serial += 1
        return f'glue/{self.serial:03d}_{label}'

    def constant(self, value, dtype=np.float32):
        name = self.name('constant')
        self.consts.append(numpy_helper.from_array(np.asarray(value, dtype=dtype), name))
        return name

    def op(self, kind, *inputs, name=None, **attrs):
        output = name or self.name(kind)
        self.nodes.append(h.make_node(kind, inputs, [output], name=self.name(kind), **attrs))
        return output

    def cast(self, x, to):
        return self.op('Cast', x, to=to)

    def rnd(self, x):
        return self.cast(self.cast(x, T.FLOAT16), T.FLOAT)

    def sliced(self, x, start, end):
        return self.op('Slice', x, self.constant([start], np.int64), self.constant([end], np.int64),
                       self.constant([1], np.int64))

    def lerp(self, a, b, weight):
        return self.op('Add', self.op('Mul', a, self.op('Sub', self.constant(1), weight)),
                       self.op('Mul', b, weight))

    def reduce_taps(self, x, height, width):
        """Same four-value reduction as warp::sum_quad, without an opaque AveragePool layer."""
        ends = self.constant([height, width], np.int64)
        axes = self.constant([2, 3], np.int64)
        step = self.constant([2, 2], np.int64)
        a, b, c, d = [self.op('Slice', x, self.constant([y, z], np.int64), ends, axes, step)
                      for y, z in [(0, 0), (0, 1), (1, 0), (1, 1)]]
        return self.op('Mul', self.op('Add', self.op('Add', a, b), self.op('Add', c, d)), self.constant(.25))

    def lift(self, y, d, ph, pw, last):
        # Half-pixel Resize at the actual consumer taps. Constant dyadic weights avoid normalized-grid error.
        z = self.op('DepthToSpace', self.cast(y, T.FLOAT), blocksize=2, mode='CRD')
        if not last:
            z = self.sliced(z, 0, 4)
        for axis, p, n in [(3, pw, self.width // d), (2, ph, self.height // d)]:
            q = np.clip((p + .5) / d - .5, 0, n - 1)
            lo = q.astype(np.int32)
            hi = np.minimum(lo + 1, n - 1)
            weight = (q - lo).astype(np.float32).reshape((1, 1, 1, -1) if axis == 3 else (1, 1, -1, 1))
            z = self.lerp(self.op('Gather', z, self.constant(lo, np.int32), axis=axis),
                          self.op('Gather', z, self.constant(hi, np.int32), axis=axis), self.constant(weight))
        return self.rnd(z)

    def warp(self, flow, planes, ph, pw, mode):
        xy = []
        for c, p, n in [(0, pw.reshape(1, 1, 1, -1), self.width),
                        (1, ph.reshape(1, 1, -1, 1), self.height)]:
            v = self.op('Add', self.sliced(flow, c, c + 1), self.constant(p))
            xy.append(self.op('Clip', v, self.constant(0), self.constant(n - 1)))
        if mode == 'grid':
            norm = [self.op('Sub', self.op('Mul', v, self.constant(2 / (n - 1))), self.constant(1))
                    for v, n in zip(xy, (self.width, self.height))]
            grid = self.op('Transpose', self.op('Concat', *norm, axis=1), perm=[0, 2, 3, 1])
            return [self.rnd(self.op('GridSample', self.cast(p, T.FLOAT), grid, mode='bilinear',
                                     padding_mode='border', align_corners=1)) for p, _ in planes]
        # Pixel coordinates, no round trip to [-1,1]. Indices reused for RGB and the encoding.
        floors = [self.op('Floor', v) for v in xy]
        weight = [self.op('Sub', v, lo) for v, lo in zip(xy, floors)]
        low = [self.cast(lo, T.INT32) for lo in floors]
        high = [self.op('Min', self.op('Add', lo, self.constant(1, np.int32)), self.constant(n - 1, np.int32))
                for lo, n in zip(low, (self.width, self.height))]
        indices = []
        for yy in [low[1], high[1]]:
            for xx in [low[0], high[0]]:
                offset = self.op('Add', self.op('Mul', yy, self.constant(self.width, np.int32)), xx)
                indices.append(self.op('Reshape', offset, self.constant([len(ph), len(pw)], np.int64)))
        out = []
        for p, channels in planes:
            flat = self.op('Reshape', self.cast(p, T.FLOAT), self.constant([1, channels, -1], np.int64))
            a, b, c, d = [self.op('Gather', flat, index, axis=2) for index in indices]
            out.append(self.rnd(self.lerp(self.lerp(a, b, weight[0]), self.lerp(c, d, weight[0]), weight[1])))
        return out


def explicit_cpu_piece(model):
    """ORT CPU inserts a precision-free upcast and can bypass an FP16 producer boundary.

    Promote convolutions explicitly and keep both half round trips as explicit Cast nodes instead.
    This is a CPU diagnostic graph only; the TensorRT candidate retains the original half layers.
    """
    m = promote(model)
    x, y = m.graph.input[0].name, m.graph.output[0].name
    x32, y32 = x + '/explicit_f32', y + '/explicit_f32'
    for node in m.graph.node:
        for values in (node.input, node.output):
            for i, value in enumerate(values):
                if value == x:
                    values[i] = x32
                elif value == y:
                    values[i] = y32
    return ([h.make_node('Cast', [x], [x32], to=T.FLOAT), *m.graph.node,
             h.make_node('Cast', [y32], [y], to=T.FLOAT16)], list(m.graph.initializer))


def fusion(pieces, k, height, width, mode, cpu_explicit=False, pool='avg'):
    a, b = pieces[k], pieces[k + 1]
    d = SCALE[k + 1]
    ph, pw = points(height, d), points(width, d)
    g = Graph()
    g.height, g.width = height, width
    x = a.graph.input[0].name
    ys = [f'prev_y{i}' for i in range(k)] + [a.graph.output[0].name, b.graph.output[0].name]
    x_next = b.graph.input[0].name
    inputs = [h.make_tensor_value_info(x, T.FLOAT16, shape(k, height, width))]
    for i in range(k):
        inputs.append(h.make_tensor_value_info(ys[i], T.FLOAT16, shape(i, height, width, True)))
    inputs.extend(h.make_tensor_value_info(p, T.FLOAT16, [1, c, height, width])
                  for p, c in [('rgb_a', 3), ('rgb_b', 3), ('enc_a', 4), ('enc_b', 4)])
    inputs.append(h.make_tensor_value_info('time', T.FLOAT16, [1, 1, 1, 1]))
    accumulated = None
    for i in range(k + 1):
        z = g.lift(ys[i], SCALE[i], ph, pw, i == k)
        v = g.sliced(z, 0, 4) if i == k else z
        v = g.op('Mul', v, g.constant(SCALE[i]))
        accumulated = v if accumulated is None else g.rnd(g.op('Add', accumulated, v))
    attrs = g.sliced(z, 4, 13)
    wa, ea = g.warp(g.sliced(accumulated, 0, 2), [('rgb_a', 3), ('enc_a', 4)], ph, pw, mode)
    wb, eb = g.warp(g.sliced(accumulated, 2, 4), [('rgb_b', 3), ('enc_b', 4)], ph, pw, mode)
    time = g.op('Expand', g.cast('time', T.FLOAT), g.constant([1, 1, len(ph), len(pw)], np.int64))
    fl = g.rnd(g.op('Mul', accumulated, g.constant(1 / d)))
    parts = [wa, wb, ea, eb, time, attrs, fl]
    if d != 1 and pool == 'slices':
        # Reduce each group before concatenating: this avoids exposing a full-lattice 28-channel tensor.
        parts = [g.reduce_taps(p, len(ph), len(pw)) for p in parts]
    full = g.op('Concat', *parts, axis=1)
    if d != 1 and pool == 'avg':
        full = g.op('AveragePool', full, kernel_shape=[2, 2], strides=[2, 2])
    g.op('Cast', full, name=x_next, to=T.FLOAT16)
    outputs = [h.make_tensor_value_info(ys[i], T.FLOAT16, shape(i, height, width, True)) for i in [k, k + 1]]
    an, ai = explicit_cpu_piece(a) if cpu_explicit else (a.graph.node, a.graph.initializer)
    bn, bi = explicit_cpu_piece(b) if cpu_explicit else (b.graph.node, b.graph.initializer)
    graph = h.make_graph([*an, *g.nodes, *bn], f'RIFE425-B{k}-glue-B{k+1}-{mode}',
                         inputs, outputs, [*ai, *g.consts, *bi])
    model = h.make_model(graph, opset_imports=[h.make_opsetid('', 16)], ir_version=a.ir_version)
    onnx.checker.check_model(model, full_check=True)
    return model, x_next, ys


def bilinear(arr, y, x):
    """Independent direct x+flow sampling, same f32 arithmetic / boundary rounding as native glue."""
    _, height, width = arr.shape
    y, x = np.clip(y, 0, height - 1), np.clip(x, 0, width - 1)
    iy, ix = y.astype(np.int32), x.astype(np.int32)
    jy, jx = np.minimum(iy + 1, height - 1), np.minimum(ix + 1, width - 1)
    wy, wx = (y - iy).astype(np.float32), (x - ix).astype(np.float32)
    a, b, c, d = [arr[:, yy, xx].astype(np.float32) for yy, xx in [(iy, ix), (iy, jx), (jy, ix), (jy, jx)]]
    return (a * (1 - wx) + b * wx) * (1 - wy) + (c * (1 - wx) + d * wx) * wy


def half(x):
    return x.astype(np.float16).astype(np.float32)


def cpu_glue(rgb, enc, time, prev, k):
    """Native glue: decode CRD, FP16 rounding at each Resize/flow Add/warp, four-tap downsample."""
    height, width = rgb[0].shape[-2:]
    d = SCALE[k]
    py, px = np.meshgrid(points(height, d), points(width, d), indexing='ij')
    flow = None
    if k == 0:
        v = np.concatenate([rgb[0][0], rgb[1][0], enc[0][0], enc[1][0], np.full((1, height, width), time, np.float16)])
        stack = v[:, py.astype(np.int32), px.astype(np.int32)].astype(np.float32)
    else:
        for i, y in enumerate(prev):
            y = y[0].reshape(13, 2, 2, y.shape[2], y.shape[3]).transpose(0, 3, 1, 4, 2).reshape(13, 2 * y.shape[2], 2 * y.shape[3])
            if i != k - 1:
                y = y[:4]
            z = half(bilinear(y, (py + .5) / SCALE[i] - .5, (px + .5) / SCALE[i] - .5))
            f = z[:4] * SCALE[i]
            flow = f if flow is None else half(flow + f)
        warped = []
        for srcs in (rgb, enc):
            for i, src in enumerate(srcs):
                warped.append(half(bilinear(src[0], py + flow[2 * i + 1], px + flow[2 * i])))
        stack = np.concatenate([*warped, np.full((1, *px.shape), time, np.float32), z[4:], half(flow / d)])
    if d != 1:
        stack = ((stack[:, 0::2, 0::2] + stack[:, 0::2, 1::2]) +
                 (stack[:, 1::2, 0::2] + stack[:, 1::2, 1::2])) * .25
    return np.ascontiguousarray(stack[None].astype(np.float16))


def session(model, threads):
    opt = ort.SessionOptions()
    opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    opt.intra_op_num_threads = threads
    opt.inter_op_num_threads = 1
    return ort.InferenceSession(model.SerializeToString(), opt, providers=['CPUExecutionProvider'])


def metrics(reference, candidate):
    diff = np.abs(reference.astype(np.float32) - candidate.astype(np.float32))
    rms = math.sqrt(float(np.mean(diff * diff, dtype=np.float64)))
    return {'shape': list(diff.shape), 'bit_equal_fraction': float(np.mean(reference.view(np.uint16) == candidate.view(np.uint16))),
            'nonfinite': int(np.count_nonzero(~np.isfinite(candidate))), 'max_abs': float(np.max(diff)),
            'p99_abs': float(np.quantile(diff, .99)), 'rms': rms, 'psnr_peak1_db': -20 * math.log10(rms) if rms else None,
            'channel_max_abs': [float(x) for x in np.max(diff, axis=(0, 2, 3))]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--original', type=Path, required=True)
    p.add_argument('--pieces', type=Path, required=True, help='directory containing the fixed-shape pieces')
    p.add_argument('--video', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--height', type=int, default=1080)
    p.add_argument('--width', type=int, default=1920)
    p.add_argument('--first', type=int, default=1, choices=[1, 3])
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--mode', action='append', choices=['direct', 'grid'])
    args = p.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    source = onnx.load(args.original)
    source_sha = sha(args.original)
    video = frames(str(args.video), (args.width, args.height), 3)
    rgb = [np.ascontiguousarray(pad(video[i])[0][None].astype(np.float16)) for i in [0, 2]]
    height, width = rgb[0].shape[-2:]
    prefix = f'rife_v4.25-fusion3-{height}x{width}-{source_sha[:16]}-'
    paths = [args.pieces / (prefix + f'bloc{i}.onnx') for i in range(args.first + 2)]
    encode_path = args.pieces / (prefix + 'encode.onnx')
    models = [onnx.load(p) for p in paths]
    encoder = onnx.load(encode_path)
    original_weights = {x.name: x.raw_data for x in source.graph.initializer}
    for m in [*models, encoder]:
        for x in m.graph.initializer:
            if x.name not in original_weights or x.raw_data != original_weights[x.name]:
                raise ValueError(f'weight not from original: {x.name}')
    sess = [session(m, args.threads) for m in models]
    es = session(encoder, args.threads)
    enc = [es.run(None, {es.get_inputs()[0].name: a})[0] for a in rgb]
    common = dict(zip(['rgb_a', 'rgb_b', 'enc_a', 'enc_b'], [*rgb, *enc]))
    def dump(name, t, directory):
        file = directory / (name.replace('/', '_').strip('_') + '.f16')
        np.ascontiguousarray(t.astype('<f2')).tofile(file)
        return {'path': str(file.resolve()), 'shape': list(t.shape), 'sha256': sha(file)}
    common_files = {name: dump(name, arr, args.out) for name, arr in common.items()}
    candidates = {}
    for mode in (args.mode or ['direct', 'grid']):
        model, boundary, ys = fusion(models, args.first, height, width, mode)
        path = args.out / (mode + '.onnx')
        onnx.save(model, path)
        # Unlike the CPU execution of original FP16 nodes, this preserves the intended FP16 tensor
        # boundary before and after the glue. See explicit_cpu_piece() and the report.
        model, boundary, ys = fusion(models, args.first, height, width, mode, cpu_explicit=True)
        model.graph.output.append(h.make_tensor_value_info(boundary, T.FLOAT16, shape(args.first + 1, height, width)))
        debug = session(model, args.threads)
        candidates[mode] = (debug, ys, path)
    evidence = {'original': str(args.original.resolve()), 'original_sha': source_sha, 'video': str(args.video.resolve()),
                'video_sha': sha(args.video), 'frames': [0, 2], 'padded_size': [height, width],
                'first': args.first, 'ort': ort.__version__, 'providers': ['CPUExecutionProvider'],
                'piece_sha': {str(p): sha(p) for p in [*paths, encode_path]}, 'common': common_files, 'times': {}}
    for time in [.25, .75]:
        directory = args.out / f't{time}'
        directory.mkdir()
        y = []
        x = []
        for i, s in enumerate(sess):
            x.append(cpu_glue(rgb, enc, time, y, i))
            y.append(s.run(None, {s.get_inputs()[0].name: x[-1]})[0])
            print(f't={time} block{i}: {x[-1].shape} -> {y[-1].shape}', flush=True)
        k = args.first
        input_data = {models[k].graph.input[0].name: x[k], **{f'prev_y{i}': y[i] for i in range(k)},
                      **common, 'time': np.array([[[[time]]]], dtype=np.float16)}
        files = {name: common_files[name] if name in common_files else dump(name, arr, directory)
                 for name, arr in input_data.items()}
        row = {'inputs': files, 'oracle': {'y_first': dump('y_first', y[k], directory),
                'x_next': dump('x_next', x[k + 1], directory), 'y_next': dump('y_next', y[k + 1], directory)}, 'results': {}}
        for mode, (debug, ys, path) in candidates.items():
            first, last, boundary = debug.run(None, input_data)
            status = {'model': str(path.resolve()), 'model_sha': sha(path), 'y_first': metrics(y[k], first),
                      'x_next': metrics(x[k + 1], boundary), 'y_next': metrics(y[k + 1], last)}
            row['results'][mode] = status
            print(f't={time} {mode}: ' + json.dumps({name: {x: v for x, v in result.items() if x != 'channel_max_abs'}
                  for name, result in status.items() if isinstance(result, dict)}), flush=True)
        evidence['times'][str(time)] = row
        (args.out / 'manifest.json').write_text(json.dumps(evidence, indent=2))


if __name__ == '__main__':
    main()
