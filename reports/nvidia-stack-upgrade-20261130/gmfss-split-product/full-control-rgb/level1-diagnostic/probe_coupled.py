#!/usr/bin/env python3
"""Rejeu du flot amont et des logits qui en dépendent, avec les vraies convolutions."""

import argparse
import os
from pathlib import Path

import numpy as np
import onnx
from scipy import sparse
from scipy.sparse.linalg import splu

from probe_level1 import (CASE, FLOW, FLOW_SHAPE, LOGITS, LOGIT_SHAPE, MID_SHAPE, ROLES, make_cut,
                          margins, oracle, p, replay, resize_fit, residual_energy, rgb, stats, tensor)


FEATURE = '__m3_precision__1764'
FEATURE_TAP = '/flownet/transformer_1/Transpose_3_output_0'
FEATURE_SHAPE = (2, 128, *FLOW_SHAPE[-2:])
LOGITS_CNN = '__m3_precision__2074'
SHAPE = MID_SHAPE[-2:]
STEP = np.float32(2**-8)


def make_cnn_model():
    model_path = rgb.gpu.MODEL
    model = onnx.load(model_path)
    graph = model.graph
    initializers = {v.name: v for v in graph.initializer}
    producers = {v: i for i, n in enumerate(graph.node) for v in n.output}
    seen = {FLOW, FEATURE}
    keep, weights, todo = set(), set(), [LOGITS_CNN]
    while todo:
        value = todo.pop()
        if value in seen:
            continue
        seen.add(value)
        if value in initializers:
            weights.add(value)
            continue
        index = producers[value]
        keep.add(index)
        todo.extend(graph.node[index].input)
    nodes = [graph.node[i] for i in sorted(keep)]
    p.check([node.op_type for node in nodes] == ['Concat', 'Cast', 'Cast', 'Conv', 'Relu',
                                                 'Cast', 'Cast', 'Conv'], 'topologie CNN')
    convs = [node for node in nodes if node.op_type == 'Conv']
    for node, size, pad in zip(convs, (3, 1), (1, 0), strict=True):
        attributes = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
        p.check(attributes == {'dilations': [1, 1], 'group': 1, 'kernel_shape': [size] * 2,
                               'pads': [pad] * 4, 'strides': [1, 1]}, 'champ réceptif CNN')
    cut = onnx.helper.make_graph(nodes, 'learned-upsample-cnn',
                                [tensor(FLOW, FLOW_SHAPE), tensor(FEATURE, FEATURE_SHAPE)],
                                [tensor(LOGITS_CNN, LOGIT_SHAPE)],
                                initializer=[initializers[name] for name in sorted(weights)])
    graph.CopyFrom(cut)
    onnx.checker.check_model(model)
    return model


def jacobian(project, preflow):
    height, width = FLOW_SHAPE[-2:]
    low_y, low_x = np.indices((height, width))
    y, x = np.indices(SHAPE)
    rowids = np.arange(y.size).reshape(SHAPE)
    part = []
    for component in (0, 1):
        for color in range(9):
            cy, cx = divmod(color, 3)
            perturbed = np.zeros_like(preflow)
            perturbed[:, component, (low_y % 3 == cy) & (low_x % 3 == cx)] = STEP
            _, plus = project(preflow + perturbed)
            _, minus = project(preflow - perturbed)
            derivative = (plus.astype(np.float64) - minus) / (2 * float(STEP))
            for offset in range(9):
                dy, dx = divmod(offset, 3)
                near_y, near_x = y // 4 + dy - 1, x // 4 + dx - 1
                valid = ((near_y >= 0) & (near_y < height) & (near_x >= 0) & (near_x < width) &
                         (near_y % 3 == cy) & (near_x % 3 == cx))
                columns = component * height * width + (near_y * width + near_x)[valid]
                rows = rowids[valid]
                part.append((np.r_[rows, rows + y.size], np.tile(columns, 2),
                             derivative[:, :, valid].reshape(2, -1)))
    rows = np.concatenate([a[0] for a in part])
    columns = np.concatenate([a[1] for a in part])
    return [sparse.csr_matrix((np.concatenate([a[2][direction] for a in part]), (rows, columns)),
                              shape=(2 * y.size, 2 * height * width)) for direction in (0, 1)]


def fit(project, start, target_middle, matrices, training):
    next_flow = start.copy()
    matrices = [a[training] for a in matrices]
    solve = [splu((a.T @ a).tocsc()).solve for a in matrices]
    for _ in range(3):
        _, middle = project(next_flow)
        error = (target_middle - middle).reshape(2, -1)[:, training]
        delta = np.stack([s(a.T @ d) for s, a, d in zip(solve, matrices, error, strict=True)])
        next_flow = (next_flow + delta.reshape(FLOW_SHAPE)).astype(np.float32)
    return next_flow


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    p.check(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and not args.out.exists(), 'CPU/rapport neuf')
    decision, capture = rgb.checked_capture()
    reference, preflow, logits, entry, [feature] = oracle(((FEATURE_TAP, FEATURE_SHAPE),))
    actual = np.concatenate([capture[role] for role in ROLES])
    cnn = p.mask.session(make_cnn_model().SerializeToString())
    session, cut_sha = make_cut()

    def new_logits(flow):
        return cnn.run(None, {FLOW: flow, FEATURE: feature})[0]

    def project(flow):
        full, _, mid = replay(session, flow, new_logits(flow))
        return full, mid

    p.check(p.mask.arr_sha(new_logits(preflow)) == p.mask.arr_sha(logits), 'logits CNN oracles différents')
    expected, mid = project(preflow)
    p.check(p.mask.arr_sha(expected) == p.mask.arr_sha(np.concatenate([reference[r] for r in ROLES])),
            'coupe couplée différente')
    matrices = jacobian(project, preflow)
    print('CNN réel et jacobienne 3×3 vérifiés', flush=True)
    yy, xx = np.indices(SHAPE)
    heldout = np.tile(((yy + xx) % 2 == 0).ravel(), 2)
    rng = np.random.default_rng(20261130)
    # Contrôle avec le même préflot perturbé dans les deux branches.
    known = rng.standard_normal(preflow.shape, dtype=np.float32) * np.float32(0.0007)
    full_control, _ = project(preflow + known)
    truth = reference[p.mask.METRIC][0, 12:14].astype(bool)

    def flips(pair):
        return np.count_nonzero(margins(pair[0], pair[1])[1] != truth, axis=(1, 2)).tolist()

    rows = {}
    for name, output in [('real_mixed', actual), ('coupled_flow_positive', full_control)]:
        delta = output.astype(np.float64) - expected
        middle, _ = resize_fit(delta)
        target = mid.astype(np.float64) + middle
        row = {}
        for fit_name, training in [('all', np.ones_like(heldout)), ('heldout', ~heldout)]:
            inferred = fit(project, preflow, target, matrices, training)
            recovered, recovered_mid = project(inferred)
            error = output.astype(np.float64) - recovered
            remainder = (expected.astype(np.float64) + error).astype(np.float32)
            projected_error = (target - recovered_mid).reshape(2, -1)[:, heldout]
            validation_signal = middle.reshape(2, -1)[:, heldout]
            row[fit_name] = {'remaining': stats(error), 'remaining_energy_fraction': residual_energy(error, delta),
                             'remaining_mask_flips': flips(remainder), 'fitted_mask_flips': flips(recovered),
                             'heldout_middle_energy_fraction': [residual_energy(r, d) for r, d in
                                                               zip(projected_error, validation_signal, strict=True)],
                             'inferred_preflow_delta': stats(inferred - preflow)}
            if name == 'coupled_flow_positive':
                row[fit_name]['known_preflow_delta_recovery'] = stats(inferred - preflow - known)
        rows[name] = row
        print(name, row['all']['remaining_energy_fraction'], row['all']['remaining_mask_flips'],
              row['heldout']['heldout_middle_energy_fraction'], flush=True)
    p.dump(args.out, {'case': CASE, 'plan_sha256': decision['plan_sha'], 'model_sha256': decision['model_sha'],
                      'cut_sha256': cut_sha, 'input_sha256': entry['input_sha256'], 'cnn_logits_oracle_exact': True,
                      'oracle_nine_bindings_exact': True, 'cut_oracle_level1_bindings_exact': True,
                      'held_out': 'pixels intermédiaires (y+x) pairs, fit sur les autres',
                      'jacobian': {'centered_step': float(STEP), 'support': '3x3', 'iterations': 3}, 'results': rows})


if __name__ == '__main__':
    main()
