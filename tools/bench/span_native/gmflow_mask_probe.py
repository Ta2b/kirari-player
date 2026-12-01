"""Diagnostic CPU de la cohérence MetricNet M3 (sans modèle GMFlow exécuté).

replay : relit seulement les flots/oracles déjà archivés, NumPy indépendant.
stage : extrait les 2 warps/Greater du graphe FP32 exact et décrit les taps TRT
du contrôle complet. Aucun plan, GPU, changement de seuil ni de poids.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np
import onnx
from onnx import helper, numpy_helper

from gmflow_m3 import (CASE_NAMES, MODEL_SHA256, OUTPUTS, SHAPE, contract, digest, inspection,
                       raw_filename, require, verify_prepare, write_json)
from gmflow_precision_islands import F32, original_model

FLOW0 = '/Div_1_output_0'
FLOW1 = '/Div_2_output_0'
METRIC = '/metricnet/Concat_30_output_0'
ALPHA = float(np.float16(0.01))  # mot livré, attesté par le Constant_136 réel avant replay
BETA = 0.5
MARGIN_LEVELS = (1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2)


def tap_shape(role):
    n, c, h, w = OUTPUTS[FLOW0]
    if role.startswith('grid'):
        return n, h, w, 2
    if role.startswith(('flow', 'warp', 'sum')):
        return n, c, h, w
    return n, h, w


def graph_taps(model):
    nodes = {n.name: n for n in model.graph.node}

    def op(name, kind):
        n = nodes['/metricnet/' + name]
        require(n.op_type == kind, f'opérateur inattendu : {name}')
        return n

    def constant(name):
        n = op(name, 'Constant')
        return float(numpy_helper.to_array(next(a.t for a in n.attribute if a.name == 'value')))

    require(constant('Constant_136') == ALPHA and constant('Constant_137') == BETA,
            'seuil de cohérence inattendu')
    g0, g1 = op('GridSample_2', 'GridSample'), op('GridSample_3', 'GridSample')
    for g in (g0, g1):
        attrs = {a.name: helper.get_attribute_value(a) for a in g.attribute}
        require(attrs == {'align_corners': 1, 'mode': b'bilinear', 'padding_mode': b'zeros'},
                'convention de warp inattendue')
    left, right = op('ReduceL2_2', 'ReduceL2'), op('ReduceL2_3', 'ReduceL2')
    norm0, norm1 = op('ReduceL2', 'ReduceL2'), op('ReduceL2_1', 'ReduceL2')
    threshold = op('Add_11', 'Add')
    threshold_sum, scaled = op('Add_6', 'Add'), op('Mul_8', 'Mul')
    require(list(threshold_sum.input) == [norm0.output[0], norm1.output[0]] and
            list(scaled.input) == [threshold_sum.output[0], op('Constant_136', 'Constant').output[0]] and
            list(threshold.input) == [scaled.output[0], op('Constant_137', 'Constant').output[0]],
            'formule du seuil inattendue')
    for n in (left, right, norm0, norm1):
        require({a.name: helper.get_attribute_value(a) for a in n.attribute} == {'axes': [1], 'keepdims': 0},
                'norme de cohérence inattendue')
    mask0, mask1 = op('Greater', 'Greater'), op('Greater_1', 'Greater')
    require(list(mask0.input) == [left.output[0], threshold.output[0]] and
            list(mask1.input) == [right.output[0], threshold.output[0]], 'comparaison de cohérence inattendue')
    res0, res1 = op('Add_9', 'Add'), op('Add_10', 'Add')
    require(list(res0.input)[0] == norm0.input[0] and list(res1.input)[0] == norm1.input[0] and
            left.input[0] == res0.output[0] and right.input[0] == res1.output[0], 'sens des flots inattendu')
    require(op('Cast_28', 'Cast').input[0] == g0.output[0] and
            op('Cast_35', 'Cast').input[0] == g1.output[0], 'warp de cohérence inattendu')
    cast0, cast1 = op('Cast_6', 'Cast'), op('Cast_17', 'Cast')
    require(cast0.input[0] == norm0.input[0] and cast1.input[0] == norm1.input[0] and
            g0.input[0] == cast1.output[0] and g1.input[0] == cast0.output[0] and
            op('Add_7', 'Add').input[1] == cast0.output[0] and op('Add_8', 'Add').input[1] == cast1.output[0],
            'sens du warp/grille inattendu')
    require(op('Cast_36', 'Cast').input[0] == mask0.output[0] and
            op('Cast_37', 'Cast').input[0] == mask1.output[0], 'consommateur des masques inattendu')
    require(op('Unsqueeze_22', 'Unsqueeze').input[0] == op('Cast_36', 'Cast').output[0] and
            op('Unsqueeze_23', 'Unsqueeze').input[0] == op('Cast_37', 'Cast').output[0],
            'ordre Cast des canaux 12/13 inattendu')
    # Pour le modèle élargi, les noms de certaines sorties sont renommés, mais les producteurs et l'ordre
    # des Concat sont les mêmes. Le masque 0 est le premier plan après les 12 plans continus.
    require(list(op('Concat_29', 'Concat').input) == [op('Unsqueeze_22', 'Unsqueeze').output[0],
                                                     op('Unsqueeze_23', 'Unsqueeze').output[0]],
            'ordre des masques inattendu')
    require(op('Concat_30', 'Concat').input[-1] == op('Concat_29', 'Concat').output[0],
            'ports 12/13 inattendus')
    return {'flow0': norm0.input[0], 'flow1': norm1.input[0],
            'grid0': g0.input[1], 'grid1': g1.input[1], 'warp0': g0.output[0], 'warp1': g1.output[0],
            'sum0': res0.output[0], 'sum1': res1.output[0],
            'norm0': norm0.output[0], 'norm1': norm1.output[0],
            'lhs0': left.output[0], 'lhs1': right.output[0], 'rhs': threshold.output[0],
            'mask0': mask0.output[0], 'mask1': mask1.output[0]}


def grid_sample(flow, source, *, dtype=np.float32, normalized=True):
    """Bilinéraire zeros, align_corners=True. Coordonnées GEMFlow en pixels, ordre ONNX explicite.

    Référence NumPy indépendante (pas une reproduction promise bit à bit du kernel ORT/TRT).
    normalized=False teste l'effet numérique de supprimer l'aller-retour normalisé, pas une variante produit.
    """
    require(flow.shape == source.shape and flow.ndim == 3 and flow.shape[0] == 2, 'flow 2×H×W attendu')
    _, h, w = flow.shape
    require(h > 1 and w > 1, 'axes dégénérés')
    flow, source = flow.astype(dtype, copy=False), source.astype(dtype, copy=False)
    x = np.arange(w, dtype=dtype)[None, :] + flow[0]
    y = np.arange(h, dtype=dtype)[:, None] + flow[1]
    if normalized:
        x = ((dtype(2) * x / dtype(w-1) - dtype(1)) + dtype(1)) * dtype(w-1) * dtype(0.5)
        y = ((dtype(2) * y / dtype(h-1) - dtype(1)) + dtype(1)) * dtype(h-1) * dtype(0.5)
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    x1, y1 = x0+1, y0+1
    wx, wy = x-x0.astype(dtype), y-y0.astype(dtype)

    def at(xi, yi):
        valid = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
        return np.where(valid[None], source[:, yi.clip(0, h-1), xi.clip(0, w-1)], dtype(0))

    wx, wy = wx[None], wy[None]
    return (((at(x0, y0) * ((dtype(1)-wx)*(dtype(1)-wy))) +
             (at(x1, y0) * (wx*(dtype(1)-wy)))) +
            (at(x0, y1) * ((dtype(1)-wx)*wy))) + (at(x1, y1) * (wx*wy))


def margins(a, b, *, dtype=np.float32, normalized=True):
    a, b = a.astype(dtype, copy=False), b.astype(dtype, copy=False)

    def l2(flow):
        return np.sqrt(flow[0]*flow[0]+flow[1]*flow[1])

    lhs0 = l2(a + grid_sample(a, b, dtype=dtype, normalized=normalized))
    lhs1 = l2(b + grid_sample(b, a, dtype=dtype, normalized=normalized))
    rhs = dtype(ALPHA) * (l2(a)+l2(b)) + dtype(BETA)
    return np.stack([lhs0-rhs, lhs1-rhs]), np.stack([lhs0 > rhs, lhs1 > rhs])


def margin_stats(margin, mask, truth):
    require(margin.shape == mask.shape == truth.shape and np.isfinite(margin).all(), 'marge non finie')
    result = []
    for m, got, expected in zip(margin, mask, truth, strict=True):
        absolute = np.abs(m)
        flipped = got != expected
        result.append({'flips_vs_oracle': int(np.count_nonzero(flipped)),
                       'flips_max_abs_margin': float(absolute[flipped].max()) if np.any(flipped) else 0.0,
                       'near_threshold': {str(level): int(np.count_nonzero(absolute <= level))
                                          for level in MARGIN_LEVELS},
                       'exact_ties': int(np.count_nonzero(m == 0))})
    return result


def replay(args):
    source = original_model(args.model)
    taps = graph_taps(source)
    require(taps['flow0'] == FLOW0 and taps['flow1'] == FLOW1, 'ports originaux inattendus')
    verify_prepare(args)
    result = {'model_sha256': MODEL_SHA256, 'alpha': ALPHA, 'beta': BETA, 'cases': {}}
    for name in CASE_NAMES:
        directory = args.prepared / name
        read = lambda role: np.memmap(directory / f'oracle-{list(OUTPUTS).index(role):02d}.f32',
                                     dtype='<f4', mode='r', shape=OUTPUTS[role])
        a, b = read(FLOW0)[0], read(FLOW1)[0]
        truth = read(METRIC)[0, 12:14]
        require(np.all((truth == 0) | (truth == 1)), 'oracle masque non binaire')
        variants = {}
        for label, af, bf, dtype, normalized in (
                ('graph32', a, b, np.float32, True), ('pixel32', a, b, np.float32, False),
                ('graph64', a, b, np.float64, True),
                ('flow-binding-half', a.astype(np.float16), b.astype(np.float16), np.float32, True)):
            margin, mask = margins(af, bf, dtype=dtype, normalized=normalized)
            variants[label] = margin_stats(margin, mask, truth)
        result['cases'][name] = variants
    write_json(args.out, result)


def stage(args):
    import fp32

    source = original_model(args.model)
    promoted = fp32.promote(source)
    taps = graph_taps(promoted)
    typed = onnx.shape_inference.infer_shapes(promoted, strict_mode=True, check_type=True)
    cut = onnx.utils.Extractor(typed).extract_model([taps['flow0'], taps['flow1']],
                                                    list(taps.values())[2:])
    # L'inférence ONNX ne connaît pas les dimensions du GridSample issu des Range/Shape dynamiques
    # de l'export. Le flux fixe 1×2×H×W, la grille 1×H×W×2, et ReduceL2 sur C sont attestés ci-dessus.
    tap_shapes = {taps[role]: tap_shape(role) for role in list(taps)[2:]}
    for value in cut.graph.output:
        shape = value.type.tensor_type.shape
        expected = tap_shapes[value.name]
        if value.type.tensor_type.HasField('shape'):
            require(tuple(d.dim_value for d in shape.dim) == expected, f'forme de tap inattendue : {value.name}')
        else:
            for dim in expected:
                shape.dim.add().dim_value = dim
    onnx.checker.check_model(cut)
    require(len(cut.graph.input) == 2 and len(cut.graph.node) < 500 and
            all(v.type.tensor_type.elem_type == F32 for v in cut.graph.input), 'coupe de masque trop large')
    require(all(n.name.startswith('/metricnet/') or n.op_type == 'Constant' for n in cut.graph.node),
            'coupe de masque contient du calcul GMFlow amont')
    full_manifest = json.loads((args.full_control.parent / 'manifest.json').read_text())
    require(full_manifest['variant'] == 'full-control' and full_manifest['original_sha256'] == MODEL_SHA256 and
            digest(args.full_control) == full_manifest['model_sha256'], 'contrôle complet non attesté')
    full = onnx.load(args.full_control)
    full_taps = graph_taps(full)
    args.out.mkdir()
    cut_path = args.out / 'metric-mask-fp32.onnx'
    onnx.save(cut, cut_path)
    receipt = {'source_sha256': MODEL_SHA256, 'cut_sha256': digest(cut_path),
               'full_control_sha256': digest(args.full_control), 'cut_node_count': len(cut.graph.node),
               'alpha': ALPHA, 'beta': BETA, 'cut_taps': taps, 'trt_debug_taps': full_taps}
    write_json(args.out / 'manifest.json', receipt)


def cut_session(cut_dir):
    # Seule la coupe à deux petits GridSample ; le backbone/CNN/transformeur GMFlow n'est pas chargé.
    import onnxruntime as ort

    receipt = json.loads((cut_dir / 'manifest.json').read_text())
    path = cut_dir / 'metric-mask-fp32.onnx'
    require(receipt['source_sha256'] == MODEL_SHA256 and digest(path) == receipt['cut_sha256'] and
            receipt['cut_node_count'] < 500, 'coupe non attestée')
    taps = receipt['cut_taps']
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.enable_cpu_mem_arena = options.enable_mem_pattern = False
    sess = ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])
    require(sess.get_providers() == ['CPUExecutionProvider'] and
            {i.name: (i.type, tuple(i.shape)) for i in sess.get_inputs()} == {
                taps['flow0']: ('tensor(float)', OUTPUTS[FLOW0]), taps['flow1']: ('tensor(float)', OUTPUTS[FLOW1])},
            'contrat CPU de la coupe inattendu')
    return sess, receipt, ort.__version__


def cut_replay(args):
    verify_prepare(args)
    sess, receipt, ort_version = cut_session(args.cut_dir)
    taps = receipt['cut_taps']
    result = {'cut_sha256': receipt['cut_sha256'], 'provider': sess.get_providers(),
              'ort_version': ort_version, 'cases': {}}
    for case in CASE_NAMES:
        directory = args.prepared / case
        read = lambda role: np.memmap(directory / f'oracle-{list(OUTPUTS).index(role):02d}.f32',
                                     dtype='<f4', mode='r', shape=OUTPUTS[role])
        lhs0, lhs1, rhs, m0, m1 = sess.run([taps[k] for k in ('lhs0', 'lhs1', 'rhs', 'mask0', 'mask1')],
                                            {taps['flow0']: read(FLOW0), taps['flow1']: read(FLOW1)})
        require(m0.dtype == m1.dtype == np.bool_ and lhs0.dtype == lhs1.dtype == rhs.dtype == np.float32,
                'types des taps de comparaison inattendus')
        require(np.array_equal(m0, lhs0 > rhs) and np.array_equal(m1, lhs1 > rhs),
                'Greater ne correspond pas à ses entrées')
        margin = np.concatenate([lhs0-rhs, lhs1-rhs], axis=0)
        mask = np.concatenate([m0, m1], axis=0)
        result['cases'][case] = margin_stats(margin, mask, read(METRIC)[0, 12:14])
    write_json(args.out, result)


def raw_tap_filename(name, mode, role):
    # TensorRT 11.5 sampleInference.cpp et samples/common/logging.h, comme raw_filename pour half.
    fmt = 'bool' if role.startswith('mask') else 'fp32'
    value = f'{name}.{mode}.{".".join(map(str,tap_shape(role)))}.{fmt}.raw'
    require(len(value) <= 150 and value.isascii(), 'nom raw inattendu')
    return re.sub(r'[^A-Za-z0-9._,\-]', '_', value)


def read_tap(path, role):
    dtype = np.uint8 if role.startswith('mask') else '<f4'
    shape = tap_shape(role)
    require(path.stat().st_size == int(np.prod(shape))*np.dtype(dtype).itemsize,
            f'taille tap invalide : {path}')
    values = np.fromfile(path, dtype=dtype).reshape(shape)
    if role.startswith('mask'):
        require(np.all((values == 0) | (values == 1)), f'masque debug non binaire : {path}')
        return values.astype(bool)
    require(np.isfinite(values).all(), f'tap non fini : {path}')
    return values


def cut_contract(document, taps):
    by_name = {name: role for role, name in taps.items()}
    seen = set()
    for tensor in document['I/O Tensors']:
        name = tensor['Name']
        require(name in by_name and name not in seen, f'port coupe inconnu/dupliqué : {name}')
        role = by_name[name]
        wanted_type = 'Bool' if role.startswith('mask') else 'Float'
        wanted_mode = 'Input' if role.startswith('flow') else 'Output'
        profiles = tensor['ProfileInfo']
        require(tensor['IOMode'] == wanted_mode and tensor['DataType'] == wanted_type and
                tensor['Location'] == 'Device' and tuple(tensor['Dimensions']) == tap_shape(role) and
                tensor['IsShapeInferenceIO'] is False and len(profiles) == 1 and
                'kLINEAR' in profiles[0]['Format'], f'contrat coupe invalide : {name}')
        seen.add(name)
    require(seen == set(by_name), 'ports coupe incomplets')


def attribution(oracle, cpu_with_candidate_flows, gpu, oracle_margin):
    upstream = cpu_with_candidate_flows != oracle
    downstream = gpu != cpu_with_candidate_flows
    total = gpu != oracle
    require(np.array_equal(total, upstream ^ downstream), 'partition des flips inattendue')
    abs_margin = np.abs(oracle_margin)
    flipped = abs_margin[total]
    return {'total_flips': int(total.sum()), 'cpu_candidate_vs_oracle': int(upstream.sum()),
            'gpu_vs_cpu_same_flows': int(downstream.sum()),
            'upstream_only': int((upstream & ~downstream).sum()),
            'downstream_only': int((downstream & ~upstream).sum()),
            'both_cancel': int((upstream & downstream).sum()),
            'oracle_margin_on_flips': {'max': float(flipped.max()) if flipped.size else 0.0,
                                       'p50': float(np.quantile(flipped, .5)) if flipped.size else 0.0,
                                       'p95': float(np.quantile(flipped, .95)) if flipped.size else 0.0}}


def compare(args):
    verify_prepare(args)
    sess, receipt, ort_version = cut_session(args.cut_dir)
    taps = receipt['cut_taps']
    roles = list(taps)[2:]
    layer_path = args.raw_dir / 'layers.json'
    layers = json.loads(layer_path.read_text())
    if args.mode == 'cut':
        cut_contract(layers, taps)
    else:
        contract(layers)
    result = {'mode': args.mode, 'ort_version': ort_version, 'cut_sha256': receipt['cut_sha256'],
              'layer_info_sha256': digest(layer_path), 'mha_count': inspection(layers)['mha_count'], 'cases': {}}
    for case in args.cases:
        directory = args.prepared / case
        raw = args.raw_dir / case
        read = lambda role: np.memmap(directory / f'oracle-{list(OUTPUTS).index(role):02d}.f32',
                                     dtype='<f4', mode='r', shape=OUTPUTS[role])
        original_flows = {'flow0': read(FLOW0), 'flow1': read(FLOW1)}
        truth = read(METRIC)[0, 12:14].astype(bool)
        original_outputs_identical = None
        if args.mode == 'cut':
            artifacts = {role: raw / raw_tap_filename(taps[role], 'input' if role.startswith('flow') else 'output', role)
                         for role in taps}
            for role, original in original_flows.items():
                require(np.array_equal(read_tap(artifacts[role], role), original), 'entrée coupe différente de l’oracle')
            actual_flows = original_flows
        else:
            require(args.full_qualified is not None, 'preuve du plan complet non instrumenté requise')
            full_identity = json.loads((args.full_qualified / 'identity.json').read_text())
            require(full_identity['model_sha256'] == receipt['full_control_sha256'] and
                    full_identity['oracle_manifest_sha256'] == digest(args.prepared / 'manifest.json'),
                    'contrôle complet différent de la coupe ou de son oracle')
            require(digest(raw / raw_filename('frames', 'input', SHAPE)) == digest(directory / 'input.f16'),
                    'entrée du plan instrumenté différente de l’oracle')
            artifacts = {role: raw / f'{role}.raw' for role in taps}
            actual_flows = {role: read_tap(artifacts[role], role) for role in original_flows}
            baseline = json.loads((args.full_qualified / case / 'metrics.json').read_text())
            original_outputs_identical = {role: digest(raw / raw_filename(role, 'output', shape)) == baseline[role]['sha256_raw']
                                          for role, shape in OUTPUTS.items()}
        actual = {role: read_tap(artifacts[role], role) for role in roles}

        def cpu(flows):
            return dict(zip(roles, sess.run([taps[role] for role in roles],
                                            {taps[k]: v for k, v in flows.items()}), strict=True))

        ideal = cpu(original_flows)
        same_flows = ideal if args.mode == 'cut' else cpu(actual_flows)
        require(np.array_equal(ideal['mask0'][0], truth[0]) and np.array_equal(ideal['mask1'][0], truth[1]),
                'la coupe CPU ne retrouve plus les masques oracle')
        float_errors = {}
        for role in [*actual_flows, *(r for r in roles if not r.startswith('mask'))]:
            a = actual_flows[role] if role in actual_flows else actual[role]
            b = original_flows[role] if role in original_flows else same_flows[role]
            error = np.abs(a.astype(np.float64)-b)
            float_errors[role] = {'max_abs': float(error.max()), 'p99_abs': float(np.quantile(error,.99))}
        rows = []
        for i in (0,1):
            expected = truth[i]
            lhs, rhs, mask = actual[f'lhs{i}'][0], actual['rhs'][0], actual[f'mask{i}'][0]
            row = attribution(expected, same_flows[f'mask{i}'][0], mask, ideal[f'lhs{i}'][0]-ideal['rhs'][0])
            row['greater_disagrees_with_taps'] = int(np.count_nonzero(mask != (lhs > rhs)))
            if args.mode == 'debug':
                output = np.fromfile(raw / raw_filename(METRIC, 'output', OUTPUTS[METRIC]), dtype='<f2').reshape(OUTPUTS[METRIC])
                row['mask_disagrees_with_original_output'] = int(np.count_nonzero(mask != output[0,12+i]))
            rows.append(row)
        result['cases'][case] = {'attribution': rows, 'float_errors': float_errors,
                                 'original_outputs_identical_to_uninstrumented': original_outputs_identical,
                                 'attribution_applies_to_uninstrumented': None if original_outputs_identical is None else all(original_outputs_identical.values())}
    write_json(args.out,result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('replay'); p.add_argument('--model', type=Path, required=True)
    p.add_argument('--prepared', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
    p.set_defaults(function=replay)
    p = sub.add_parser('stage'); p.add_argument('--model', type=Path, required=True)
    p.add_argument('--full-control', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
    p.set_defaults(function=stage)
    p = sub.add_parser('cut-replay'); p.add_argument('--model', type=Path, required=True)
    p.add_argument('--prepared', type=Path, required=True); p.add_argument('--cut-dir', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True); p.set_defaults(function=cut_replay)
    p = sub.add_parser('compare'); p.add_argument('--model', type=Path, required=True)
    p.add_argument('--prepared', type=Path, required=True); p.add_argument('--cut-dir', type=Path, required=True)
    p.add_argument('--raw-dir', type=Path, required=True); p.add_argument('--mode', choices=('cut','debug'), required=True)
    p.add_argument('--full-qualified', type=Path); p.add_argument('--cases', nargs='+', choices=CASE_NAMES,
                                                                  default=['mire-translation','mire-occlusion'])
    p.add_argument('--out', type=Path, required=True); p.set_defaults(function=compare)
    args = parser.parse_args(); args.function(args)


if __name__ == '__main__':
    main()
