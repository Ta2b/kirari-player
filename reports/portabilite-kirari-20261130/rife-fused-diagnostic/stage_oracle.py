#!/usr/bin/env python3
"""CPU-only oracle for the historical RC11 split, no GPU and no model writes."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import onnx
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'tools/bench/qualite'))
from fp32 import promote

H, W = 384, 640
DUMPS = Path('/tmp/kirari-vk-real-diagnosis')
PARTS = ROOT / 'build/chantier-nvidia/upgrade-11.5-20261130/hardware-certified-isolated/tmp/kirari-rife-fused-test'
MODELS = {'rife_v4.25': ('de0fb71ae50fe082', (8, 8, 4, 2, 1)),
          'rife_v4.22_lite': ('8b30b93ef8ab0b3c', (8, 4, 2, 1))}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metric(got, ref):
    assert got.shape == ref.shape, (got.shape, ref.shape)
    good = np.isfinite(got) & np.isfinite(ref)
    if not good.all():
        return dict(shape=list(got.shape), finite=False, nonfinite_got=int((~np.isfinite(got)).sum()),
                    nonfinite_ref=int((~np.isfinite(ref)).sum()), max_abs=None, rmse=None,
                    peak=None, db_peak=None, db_unit=None)
    delta = got.astype(np.float64) - ref.astype(np.float64)
    rmse = float(np.sqrt(np.mean(delta * delta)))
    peak = float(np.max(np.abs(ref)))
    return dict(shape=list(got.shape), finite=bool(np.isfinite(got).all()),
                max_abs=float(np.max(np.abs(delta))), rmse=rmse,
                peak=peak, db_peak=float(20 * np.log10(peak / rmse)) if rmse and peak else None,
                db_unit=float(-20 * np.log10(rmse)) if rmse else None)


def historical_signature(gpu, ref, data):
    step = np.float32(data[10, 0, 0])
    eq = gpu[0].ravel() == step
    mismatch = np.flatnonzero(~eq)
    prefix = int(mismatch[0]) if mismatch.size else int(eq.size)
    return dict(vertical_grid_step=float(step), red_prefix_matching=prefix,
                red_prefix_matching_bytes_f16=prefix * 2, red_prefix_matching_rows=prefix/W,
                red_total_matching=int(eq.sum()), channels=[metric(gpu[i:i+1], ref[i:i+1]) for i in range(3)])


def compare_half(got, ref):
    """Descriptive distance in FP16 ULPs. No common acceptance gate for model internals."""
    result = metric(got, ref)
    if result['finite']:
        def ordered(x):
            bits = x.astype(np.float16).view(np.uint16).astype(np.int32)
            return np.where((bits & 0x8000) != 0, 0x8000 - (bits & 0x7fff), 0x8000 + bits)
        ulp = np.abs(ordered(got) - ordered(ref))
        result.update(exact=int((ulp == 0).sum()), max_ulp=int(ulp.max()),
                      gt2ulp=int((ulp > 2).sum()), elements=int(ulp.size))
    return result


def rounder(half):
    return (lambda a: a.astype(np.float16).astype(np.float32)) if half else (lambda a: a)


def resize_down(a, d):
    if d == 1:
        return a
    b = d // 2 - 1
    return (a[:, b::d, b::d] + a[:, b::d, b+1::d] +
            a[:, b+1::d, b::d] + a[:, b+1::d, b+1::d]) * np.float32(.25)


def d2s(y):
    c, h, w = y.shape
    assert c == 52
    return y.reshape(c//4, 2, 2, h, w).transpose(0, 3, 1, 4, 2).reshape(c//4, h*2, w*2)


def bilinear(a, yy, xx):
    yy = np.clip(yy, 0, a.shape[1]-1)
    xx = np.clip(xx, 0, a.shape[2]-1)
    y0 = yy.astype(np.int32); x0 = xx.astype(np.int32)
    y1 = np.minimum(y0 + 1, a.shape[1]-1)
    x1 = np.minimum(x0 + 1, a.shape[2]-1)
    wy = yy - y0.astype(np.float32); wx = xx - x0.astype(np.float32)
    top = a[:, y0, x0] * (1-wx) + a[:, y0, x1] * wx
    bottom = a[:, y1, x0] * (1-wx) + a[:, y1, x1] * wx
    return top * (1-wy) + bottom * wy


GY, GX = np.mgrid[:H, :W].astype(np.float32)


def enlarge(y, d, q):
    z = d2s(y)
    if d == 1:
        return z
    return q(bilinear(z, (GY + np.float32(.5)) / d - np.float32(.5),
                      (GX + np.float32(.5)) / d - np.float32(.5)))


def warp(a, flows, q, grid=None):
    if grid is None:
        return q(bilinear(a, GY + flows[1], GX + flows[0]))
    # Oracle graphe original v1 : base et pas sont les valeurs réelles FP16 promues.
    xx = ((grid[7] + flows[0] * grid[9]) + 1) * np.float32((W-1)/2)
    yy = ((grid[8] + flows[1] * grid[10]) + 1) * np.float32((H-1)/2)
    return q(bilinear(a, yy, xx))


def glue(data, enc, ys, reductions, k, q, grid=None):
    if k == 0:
        return q(resize_down(np.concatenate((data[:6], enc, data[6:7])), reductions[0]))
    z = enlarge(ys[0], reductions[0], q)
    flow = z[:4] * reductions[0]
    for j in range(1, k):
        z = enlarge(ys[j], reductions[j], q)
        flow = q(flow + z[:4] * reductions[j])
    a = np.concatenate((warp(data[:3], flow[:2], q, grid), warp(data[3:6], flow[2:], q, grid),
                        warp(enc[:4], flow[:2], q, grid), warp(enc[4:], flow[2:], q, grid),
                        data[6:7], z[4:13], q(flow / reductions[k])))
    return q(resize_down(a, reductions[k]))


def finish(data, x, y, q, grid=None):
    z = d2s(y)
    flow = q(x[24:28] + z[:4])
    sig = q(1 / (1 + np.exp(-z[4:5])))
    a = warp(data[:3], flow[:2], q, grid)
    b = warp(data[3:6], flow[2:], q, grid)
    image = q(q(a * sig) + q(b * q(1 - sig)))
    return image, flow, sig


def session(model, threads):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    opts.log_severity_level = 3
    return ort.InferenceSession(model.SerializeToString(), opts, providers=['CPUExecutionProvider'])


def run(s, x):
    return s.run(None, {s.get_inputs()[0].name: x})[0]


def shape_output(model, shape):
    v = model.graph.output[0]
    v.CopyFrom(onnx.helper.make_tensor_value_info(v.name, v.type.tensor_type.elem_type, shape))


def main(args):
    prefix, reductions = MODELS[args.model]
    base = f'{args.model}-fusion3-{H}x{W}-{prefix}'
    piece_paths = [args.pieces / f'{base}-encode.onnx'] + [args.pieces / f'{base}-bloc{k}.onnx' for k in range(len(reductions))]
    original = [onnx.load(p) for p in piece_paths]
    models = [promote(m) for m in original]
    shapes = [(1, 4, H, W)] + [(1, 52, H//d//2, W//d//2) for d in reductions]
    for m, shape in zip(models, shapes):
        shape_output(m, shape)
    whole_path = args.dumps / f'{args.model}-promoted.onnx'
    whole = onnx.load(whole_path)
    names = [(models[0].graph.output[0].name, (2, 4, H, W))]
    for k, (m, d) in enumerate(zip(models[1:], reductions)):
        names += [(m.graph.input[0].name, (1, 15 if k == 0 else 28, H//d, W//d)),
                  (m.graph.output[0].name, shapes[k+1])]
    # Determine final flow by its actual producer, without assuming name Add_N.
    sig = next(n for n in whole.graph.node if n.op_type == 'Sigmoid')
    final_block = len(reductions)-1
    flow_split = f'/block{final_block}/Split_output_0'
    flow = next(n for n in whole.graph.node if n.op_type == 'Add' and flow_split in n.input)
    names += [(flow.output[0], (1, 4, H, W)), (sig.output[0], (1, 1, H, W))]
    existing_outputs = {v.name for v in whole.graph.output}
    for name, shape in names:
        if name not in existing_outputs:
            whole.graph.output.append(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape))
    input_path = args.dumps / f'{args.model}-{args.scene}-input.f32'
    public_input = args.dumps / f'{args.model}-{args.scene}-public-input.f32'
    if public_input.exists():
        input_path = public_input
    inp = np.fromfile(input_path, np.float32).reshape(1, 11, H, W)
    s = session(whole, args.threads)
    outputs = dict(zip([o.name for o in s.get_outputs()], s.run(None, {s.get_inputs()[0].name: inp})))
    del s, whole
    ref_enc = outputs[names[0][0]].reshape(8, H, W)
    refs_x = [outputs[names[1+2*k][0]][0] for k in range(len(reductions))]
    refs_y = [outputs[names[2+2*k][0]][0] for k in range(len(reductions))]
    ref_img = outputs['output'][0]; ref_flow = outputs[flow.output[0]][0]; ref_sig = outputs[sig.output[0]][0]
    gpu_path = args.dumps / f'{args.model}-{args.scene}-fused.f32'
    gpu = np.fromfile(gpu_path, np.float32).reshape(ref_img.shape)
    data = inp[0]
    out = dict(model=args.model, scene=args.scene, reductions=reductions, ort=ort.__version__, onnx=onnx.__version__,
               threads=args.threads, source_sha256={str(p): sha(p) for p in [input_path, whole_path, gpu_path, *piece_paths]},
               gpu_historical_final=metric(gpu, ref_img),
               gpu_historical_signature=historical_signature(gpu, ref_img, data),
               input_exact_half=bool(np.array_equal(data, rounder(True)(data))), modes={})
    print(json.dumps({'model': args.model, 'scene': args.scene, 'GPU historique': out['gpu_historical_final']}), flush=True)
    sessions = [session(m, args.threads) for m in models]
    del models, original
    for mode in ('float32', 'half-boundary', 'float32-onnx-grid'):
        q = rounder(mode == 'half-boundary')
        grid = data if mode == 'float32-onnx-grid' else None
        mode_out = dict(blocks=[])
        e = np.concatenate([q(run(sessions[0], q(data[3*j:3*j+3])[None])[0]) for j in range(2)])
        mode_out['encode'] = metric(e, ref_enc)
        print(mode, 'encode', mode_out['encode']['rmse'], flush=True)
        ys = []
        for k, d in enumerate(reductions):
            teacher_x = glue(q(data), q(ref_enc), [q(z) for z in refs_y[:k]], reductions, k, q, grid)
            teacher_y = q(run(sessions[k+1], q(refs_x[k])[None])[0])
            x = glue(q(data), e, ys, reductions, k, q, grid)
            y = q(run(sessions[k+1], x[None])[0]); ys.append(y)
            row = dict(k=k, d=d, independent_glue=metric(teacher_x, refs_x[k]),
                       independent_piece=metric(teacher_y, refs_y[k]),
                       cascaded_x=metric(x, refs_x[k]), cascaded_y=metric(y, refs_y[k]))
            mode_out['blocks'].append(row)
            print(mode, 'B'+str(k), {a: row[a]['rmse'] for a in ('independent_glue','independent_piece','cascaded_x','cascaded_y')}, flush=True)
        def triplet(x, y):
            image, flow, sig = finish(q(data), x, y, q, grid)
            return dict(image=metric(image, ref_img), flow=metric(flow, ref_flow), mask=metric(sig, ref_sig))
        mode_out['independent_finish'] = triplet(q(refs_x[-1]), q(refs_y[-1]))
        mode_out['cascaded_finish'] = triplet(x, ys[-1])
        out['modes'][mode] = mode_out
        print(mode, 'final', mode_out['cascaded_finish'], flush=True)
    if args.gpu_dump:
        folder = args.gpu_dump
        q = rounder(True)
        gpu_grid = data if args.gpu_grid == 'normalized' else None
        blobs = {}
        def read(name, shape):
            path = folder / f'{name}.f16'
            blobs[path.name] = sha(path)
            return np.fromfile(path, np.float16).astype(np.float32).reshape(shape)
        gpu_input = read('input', data.shape)
        gpu_input_legacy = read('input-legacy', data.shape)
        gpu_input_after = read('input-after', data.shape)
        # Une erreur à l'entrée est elle-même la première frontière; pas de comparaison aux autres étages
        # avec une paire différente de l'oracle. Conserver les métriques d'entrée et refuser d'inférer.
        receipt = dict(geometry=args.gpu_grid, input_to_archive=metric(gpu_input, data), input_legacy=metric(gpu_input_legacy, gpu_input),
                       input_after=metric(gpu_input_after, gpu_input), sha256=blobs)
        out['gpu_stages'] = receipt
        if np.array_equal(gpu_input, data):
            e = read('encode', ref_enc.shape)
            expected_e = np.concatenate([q(run(sessions[0], gpu_input[3*j:3*j+3][None])[0]) for j in range(2)])
            receipt['encode_to_whole'] = metric(e, ref_enc)
            receipt['encode_teacher'] = compare_half(e, expected_e)
            ys = []; receipt['blocks'] = []
            for k, d in enumerate(reductions):
                x = read(f'X{k}', refs_x[k].shape)
                y = read(f'Y{k}', refs_y[k].shape)
                good_glue = np.isfinite(e).all() and all(np.isfinite(z).all() for z in ys)
                expected_x = glue(gpu_input, e, ys, reductions, k, q, gpu_grid) if good_glue else None
                expected_y = q(run(sessions[k+1], x[None])[0]) if np.isfinite(x).all() else None
                receipt['blocks'].append(dict(k=k, d=d,
                                              glue_teacher=compare_half(x, expected_x) if expected_x is not None else None,
                                              piece_teacher=compare_half(y, expected_y) if expected_y is not None else None,
                                              x_to_whole=metric(x, refs_x[k]),
                                              y_to_whole=metric(y, refs_y[k])))
                ys.append(y)
            image = read('output', ref_img.shape)
            legacy_image = read('output-legacy', ref_img.shape)
            receipt.update(output_to_whole=metric(image, ref_img), output_legacy=metric(legacy_image, image),
                           signature=historical_signature(image, ref_img, data))
            if args.crop_height is not None:
                assert 0 < args.crop_height <= H
                top=((H-args.crop_height)//2)&~1
                crop=read('crop',(3,args.crop_height,W))
                receipt['crop_to_whole']=metric(crop,ref_img[:,top:top+args.crop_height])
                receipt['crop_to_output']=metric(crop,image[:,top:top+args.crop_height])
            if np.isfinite(x).all() and np.isfinite(ys[-1]).all():
                expected_img, expected_flow, expected_mask = finish(gpu_input, x, ys[-1], q, gpu_grid)
                receipt.update(finish_teacher=compare_half(image, expected_img),
                               final_flow_teacher_range=[float(expected_flow.min()), float(expected_flow.max())]
                               if np.isfinite(expected_flow).all() else None,
                               final_mask_teacher_range=[float(expected_mask.min()), float(expected_mask.max())]
                               if np.isfinite(expected_mask).all() else None)
            else:
                receipt['finish_teacher'] = None
        else:
            receipt['refused'] = 'entrée robuste non identique aux octets de la paire archivée'
    assert not args.out.exists(), args.out
    args.out.write_text(json.dumps(out, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=MODELS, default='rife_v4.25')
    parser.add_argument('--scene', choices=('calibration', 'anime', 'stress'), default='calibration')
    parser.add_argument('--dumps', type=Path, default=DUMPS)
    parser.add_argument('--pieces', type=Path, default=PARTS)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--gpu-dump', type=Path, help='analyse CPU des dumps bruts de stage_probe; jamais GPU')
    parser.add_argument('--gpu-grid', choices=('pixel','normalized'), default='pixel', help='contrat de colle du dump GPU, sans changer oracle whole')
    parser.add_argument('--crop-height', type=int, help='extraire le même crop lecteur de l’oracle whole, sans changer le seuil')
    main(parser.parse_args())
