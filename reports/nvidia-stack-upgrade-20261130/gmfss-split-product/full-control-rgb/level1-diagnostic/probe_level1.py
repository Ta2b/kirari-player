#!/usr/bin/env python3
"""Localisation CPU à partir des bindings TensorRT non instrumentés de GMFlow."""

import argparse
import os
from pathlib import Path
import sys

import numpy as np
import onnx
import onnxruntime as ort
from scipy import sparse
from scipy.sparse.linalg import splu


HERE = Path(__file__).resolve().parent
RGB = HERE.parent
UPSAMPLE = RGB.parent / 'gmflow-upsample-localization'
sys.path[:0] = [str(RGB), str(UPSAMPLE)]

import mixed_flow_rgb as rgb
import probe as p
from gmflow_mask_probe import margins
from prepare_cut import FLOW, FLOW_SHAPE, LOGITS, LOGIT_SHAPE, OUTS


CASE = rgb.TRANSLATION
ROLES = tuple(p.mask.FLOW[f'motion{direction}_1'] for direction in (0, 1))
ORACLE_TAPS = ('/flownet/feature_flow_attn_1/Transpose_6_output_0',
               '/flownet/upsampler/upsampler.2/Conv_output_0')
PROBS = '__m3_precision__2076'
UPSCALED = ('__m3_precision__2089', '__m3_precision__2090')
PROB_SHAPE = (2, 1, 9, 4, 4, 72, 120)
MID_SHAPE = (1, 2, 288, 480)


def tensor(name, shape):
    return onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape)


def oracle(extra_taps=()):
    from fp32 import promote

    manifest_path = p.CPU / 'manifest.json'
    p.check(p.sha(manifest_path) == p.mask.MANIFEST_SHA, 'manifest oracle')
    entry = p.load(manifest_path)['cases'][CASE]
    p.check(p.sha(p.mask.SOURCE) == p.m3.MODEL_SHA256, 'modèle stock')
    frames = rgb.load_array(p.CPU / CASE / 'input.f16', '<f2', p.m3.SHAPE,
                            entry['input_sha256'])
    bindings = {role: rgb.load_array(p.CPU / CASE / rec['file'], '<f4', rec['shape'],
                                     rec['sha256']) for role, rec in entry['outputs'].items()}
    model = promote(onnx.load(p.mask.SOURCE))
    oracle_taps = (*zip(ORACLE_TAPS, (FLOW_SHAPE, LOGIT_SHAPE), strict=True), *extra_taps)
    model.graph.output.extend([tensor(name, shape) for name, shape in oracle_taps])
    session = p.mask.session(model.SerializeToString())
    roles = tuple(bindings)
    outputs = session.run([*roles, *(name for name, _ in oracle_taps)], {'frames': frames})
    p.check(all(p.mask.arr_sha(a) == p.mask.arr_sha(bindings[n])
                for n, a in zip(roles, outputs[:len(roles)], strict=True)), 'oracle marqué différent')
    preflow, logits, *extra = outputs[len(roles):]
    return bindings, preflow, logits, entry, extra


def make_cut():
    path = UPSAMPLE / 'upsample-cut-fp32.onnx'
    p.check(p.sha(path) == p.load(UPSAMPLE / 'cut-receipt.json')['cut_sha256'], 'coupe CPU')
    model = onnx.load(path)
    model.graph.output.extend([tensor(PROBS, PROB_SHAPE),
                               *(tensor(name, MID_SHAPE) for name in UPSCALED)])
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(model.SerializeToString(), opts, providers=['CPUExecutionProvider'])
    p.check(session.get_providers() == ['CPUExecutionProvider'], 'CPU EP coupe')
    return session, p.sha(path)


def replay(session, flow, logits):
    f0, f1, weights, mid0, mid1 = session.run([*OUTS, PROBS, *UPSCALED],
                                               {FLOW: flow, LOGITS: logits})
    return np.concatenate([f0, f1]), weights, np.concatenate([mid0, mid1])


def resize_axis(size):
    position = np.clip((np.arange(2 * size) + 0.5) * 0.5 - 0.5, 0, size - 1)
    lo = position.astype(np.int32)
    hi = np.minimum(lo + 1, size - 1)
    rows = np.arange(2 * size)
    return sparse.csr_matrix((np.r_[1 - (position - lo), position - lo],
                             (np.r_[rows, rows], np.r_[lo, hi])), shape=(2 * size, size))


def resize_fit(delta):
    by = resize_axis(MID_SHAPE[-2])
    bx = resize_axis(MID_SHAPE[-1])
    solve_y = splu((by.T @ by).tocsc()).solve
    solve_x = splu((bx.T @ bx).tocsc()).solve
    middle = np.empty((2, 2, *MID_SHAPE[-2:]), dtype=np.float64)
    fitted = np.empty_like(delta)
    for direction in (0, 1):
        for component in (0, 1):
            data = delta[direction, component] / 2
            latent = solve_x(bx.T @ solve_y(by.T @ data).T).T
            middle[direction, component] = latent
            fitted[direction, component] = 2 * (bx @ (by @ latent).T).T
    return middle, fitted


def learned_matrix(weights):
    height, width = FLOW_SHAPE[-2:]
    y, x = np.indices(MID_SHAPE[-2:])
    rows, cols, values = [], [], []
    for offset in range(9):
        dy, dx = divmod(offset, 3)
        near_y, near_x = y // 4 + dy - 1, x // 4 + dx - 1
        valid = (near_y >= 0) & (near_y < height) & (near_x >= 0) & (near_x < width)
        rows.append(np.flatnonzero(valid))
        cols.append((near_y * width + near_x)[valid])
        values.append(4 * weights[0, offset, y % 4, x % 4, y // 4, x // 4][valid])
    return sparse.csr_matrix((np.concatenate(values).astype(np.float64),
                             (np.concatenate(rows), np.concatenate(cols))),
                             shape=(y.size, height * width))


def stats(error):
    return {'rmse': float(np.sqrt(np.mean(error**2))), 'max_abs': float(np.abs(error).max()),
            'p99_abs': float(np.quantile(np.abs(error), 0.99))}


def residual_energy(residual, delta):
    return float(np.sum(residual**2) / np.sum(delta**2))


def fit_learned(matrices, delta, held_out):
    shape = FLOW_SHAPE[-2:]
    heights = MID_SHAPE[-2:]
    latents, fits, validation = [], [], []
    for matrix, direction in zip(matrices, delta, strict=True):
        input_vectors = direction.reshape(2, -1).T
        fit = splu((matrix.T @ matrix).tocsc()).solve(matrix.T @ input_vectors)
        train = matrix[~held_out]
        train_target = input_vectors[~held_out]
        from_train = splu((train.T @ train).tocsc()).solve(train.T @ train_target)
        predict = matrix[held_out] @ from_train
        expected = input_vectors[held_out]
        validation.append({'reference': stats(expected), 'residual': stats(expected - predict),
                           'residual_energy_fraction': residual_energy(expected - predict, expected)})
        latents.append(fit.T.reshape(2, *shape))
        fits.append((matrix @ fit).T.reshape(2, *heights))
    return np.stack(latents), np.stack(fits), validation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    p.check(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and ort.__version__ == '1.31.0', 'CPU/ORT 1.31')
    p.check(not args.out.exists(), 'rapport neuf')
    decision, capture = rgb.checked_capture()
    reference, preflow, logits, case_entry, _ = oracle()
    expected = np.concatenate([reference[role] for role in ROLES])
    actual = np.concatenate([capture[role] for role in ROLES])
    session, cut_sha = make_cut()
    base, weights, middle = replay(session, preflow, logits)
    p.check(p.mask.arr_sha(base) == p.mask.arr_sha(expected), 'coupe≠oracle bit à bit')
    matrices = [learned_matrix(w) for w in weights]
    middle64 = middle.astype(np.float64)
    sparse_middle = np.stack([(m @ x.reshape(2, -1).T).T.reshape(2, *MID_SHAPE[-2:])
                              for m, x in zip(matrices, preflow, strict=True)])
    p.check(np.max(np.abs(sparse_middle - middle64)) < 1e-4, 'formule du learned upsample')

    delta = actual.astype(np.float64) - expected
    height, width = MID_SHAPE[-2:]
    yy, xx = np.indices((height, width))
    held_out = ((yy + xx) % 2 == 0).ravel()
    rng = np.random.default_rng(20261130)
    control_flow = rng.standard_normal(preflow.shape, dtype=np.float32)
    control_logits = rng.standard_normal(logits.shape, dtype=np.float32)
    target_rmse = stats(delta)['rmse']
    # Equaliser les amplitudes des contrôles avant attribution. Ils suivent les vrais poids.
    for noise, source in ((control_flow, 'flow'), (control_logits, 'logits')):
        perturbed, _, _ = replay(session, preflow + noise if source == 'flow' else preflow,
                                 logits + noise if source == 'logits' else logits)
        noise *= target_rmse / stats(perturbed.astype(np.float64) - expected)['rmse']

    truth = reference[p.mask.METRIC][0, 12:14].astype(bool)

    def mask_flips(pair):
        _, mask = margins(pair[0], pair[1])
        return np.count_nonzero(mask != truth, axis=(1, 2)).tolist()

    report = {'case': CASE, 'plan_sha256': decision['plan_sha'], 'mixed_model_sha256': decision['model_sha'],
              'stock_model_sha256': p.m3.MODEL_SHA256, 'cut_sha256': cut_sha, 'ort': ort.__version__,
              'input_sha256': case_entry['input_sha256'], 'oracle_nine_bindings_exact': True,
              'cut_two_flows_exact': True, 'independent_sparse_middle_vs_cut': stats(sparse_middle - middle64),
              'actual_level1_sha256': {role: p.mask.arr_sha(capture[role]) for role in ROLES},
              'actual_binding_mask_flips': np.count_nonzero(
                  capture[p.mask.METRIC][0, 12:14].astype(bool) != truth, axis=(1, 2)).tolist(),
              'held_out': 'pixels intermédiaires (y+x) pairs, fit sur les autres', 'results': {}}
    examples = {'real_mixed': (actual, None),
                'upstream_positive': (replay(session, preflow + control_flow, logits)[0], control_flow),
                'logits_positive': (replay(session, preflow, logits + control_logits)[0], None)}
    for name, (output, known_preflow) in examples.items():
        perturbation = output.astype(np.float64) - expected
        mid, resize_prediction = resize_fit(perturbation)
        inferred, learned_prediction, validation = fit_learned(matrices, mid, held_out)
        reprojected, _, _ = replay(session, (preflow + inferred).astype(np.float32), logits)
        mask_counterfactual = (expected.astype(np.float64) + output - reprojected).astype(np.float32)
        row = {'output_delta': stats(perturbation), 'resize_residual': stats(perturbation - resize_prediction),
               'resize_residual_energy_fraction': residual_energy(perturbation - resize_prediction, perturbation),
               'learned_middle_fit_residual': stats(mid - learned_prediction),
               'learned_middle_residual_energy_fraction': residual_energy(mid - learned_prediction, mid),
               'held_out_learned': validation, 'inferred_preflow_delta': stats(inferred),
               'reprojected_residual': stats(output.astype(np.float64) - reprojected),
               'reprojected_residual_energy_fraction': residual_energy(output.astype(np.float64) - reprojected,
                                                                       perturbation),
               'replayed_mask_flips': mask_flips(output), 'fitted_upstream_only_mask_flips': mask_flips(reprojected),
               'remaining_error_mask_flips': mask_flips(mask_counterfactual)}
        if known_preflow is not None:
            row['known_preflow_delta_recovery'] = stats(inferred - known_preflow)
        report['results'][name] = row
        print(name, row['resize_residual_energy_fraction'], row['reprojected_residual_energy_fraction'],
              row['replayed_mask_flips'], row['remaining_error_mask_flips'], flush=True)
    p.dump(args.out, report)


if __name__ == '__main__':
    main()
