#!/usr/bin/env python3
"""Deux IFNet fortement typés : FP32 complet et FP32 hors Conv/ConvTranspose.

Même graphe/poids, FP16 CHW aux trois entrées et à la sortie. Les variantes
gardent une identité distincte ; aucun choix de seuil à partir du candidat.
"""
import argparse
import collections
import json
from pathlib import Path
import re
import shutil
import sys

import numpy as np
import onnx
from onnx import TensorProto as TP, helper, numpy_helper

import calibrate
import localize

split = calibrate.split
HERE = calibrate.HERE
VARIANTS = ('full-f32', 'nonconv-f32', 'flow-f32')
SOURCE = HERE / 'precise-ifnet-cpu' / 'source-static.onnx'


def wrap_io(model):
    graph = model.graph
    casts = []
    for i, value in enumerate(graph.input):
        name = value.name
        internal = f'__kirari_in32_{i}'
        assert value.type.tensor_type.elem_type == TP.FLOAT
        value.type.tensor_type.elem_type = TP.FLOAT16
        for node in graph.node:
            for j, s in enumerate(node.input):
                if s == name:
                    node.input[j] = internal
        casts.append(helper.make_node('Cast', [name], [internal], name=internal, to=TP.FLOAT))
    former = list(graph.node)
    del graph.node[:]
    graph.node.extend([*casts, *former])
    for i, value in enumerate(graph.output):
        name = value.name
        internal = f'__kirari_out32_{i}'
        assert value.type.tensor_type.elem_type == TP.FLOAT
        value.type.tensor_type.elem_type = TP.FLOAT16
        for node in graph.node:
            for field in (node.input, node.output):
                for j, s in enumerate(field):
                    if s == name:
                        field[j] = internal
        graph.node.append(helper.make_node('Cast', [internal], [name], name=internal, to=TP.FLOAT16))
    return model


def mixed_convs(model, original):
    graph = model.graph
    originals = {t.name: t for t in original.graph.initializer}
    rewritten = []
    conv = 0
    for node in graph.node:
        n = onnx.NodeProto()
        n.CopyFrom(node)
        if n.op_type in ('Conv', 'ConvTranspose'):
            assert len(n.input) == 3 and len(n.output) == 1
            prefix = f'__kirari_conv16_{conv}'
            cast_in, cast_out = prefix + '_in', prefix + '_out'
            rewritten.append(helper.make_node('Cast', [n.input[0]], [cast_in], name=cast_in, to=TP.FLOAT16))
            n.input[0] = cast_in
            for i in (1, 2):
                source = originals[n.input[i]]
                assert source.data_type == TP.FLOAT16
                weight = graph.initializer.add()
                weight.CopyFrom(source)
                weight.name = prefix + f'_weight{i}'
                n.input[i] = weight.name
            external = n.output[0]
            n.output[0] = cast_out
            rewritten.append(n)
            rewritten.append(helper.make_node('Cast', [cast_out], [external], name=cast_out, to=TP.FLOAT))
            conv += 1
        else:
            rewritten.append(n)
    assert conv == 44
    del graph.node[:]
    graph.node.extend(rewritten)
    used = {s for n in graph.node for s in n.input}
    retained = [t for t in graph.initializer if t.name in used]
    del graph.initializer[:]
    graph.initializer.extend(retained)
    return model


def tower_node(node):
    # Les quatre blocs gardent leurs tours de convolution, résidus beta*MUL+ADD
    # et LeakyReLU. Tous les Resize/flow/warp/mélanges et le PixelShuffle sont hors îlot.
    return bool(re.match(r'^/ifnet/block[0-3]/(?:conv0/|convblock/|lastconv/lastconv\.0/)', node.name))


def flow_promoted(model, original):
    graph = model.graph
    former = list(graph.node)
    tower = [n for n in former if tower_node(n)]
    assert len(tower) == 148 and all(n.op_type in ('Conv', 'ConvTranspose', 'Mul', 'Add', 'LeakyRelu') for n in tower)
    tower_outputs = {s for n in tower for s in n.output}
    outer_inputs = {s for n in former if not tower_node(n) for s in n.input}
    exits = {name: f'__kirari_tower16_out_{i}' for i, name in enumerate(sorted(tower_outputs & outer_inputs))}
    assert len(exits) == 4, exits
    originals = {t.name: t for t in original.graph.initializer}
    weights = {s for n in tower for s in n.input if s in originals}
    assert len(weights) == 120 and not weights & outer_inputs
    for value in graph.initializer:
        if value.name in weights:
            assert originals[value.name].data_type == TP.FLOAT16
            value.CopyFrom(originals[value.name])
    retained_half = (tower_outputs - exits.keys()) | weights
    for v in graph.value_info:
        if v.name in retained_half:
            assert v.type.tensor_type.elem_type == TP.FLOAT
            v.type.tensor_type.elem_type = TP.FLOAT16
    entries, rewritten = {}, []
    for node in former:
        n = onnx.NodeProto()
        n.CopyFrom(node)
        if tower_node(n):
            for j, name in enumerate(n.input):
                if name in exits:
                    n.input[j] = exits[name]
                elif name not in tower_outputs and name not in weights:
                    if name not in entries:
                        tag = f'__kirari_tower16_in_{len(entries)}'
                        rewritten.append(helper.make_node('Cast', [name], [tag], name=tag, to=TP.FLOAT16))
                        entries[name] = tag
                    n.input[j] = entries[name]
            changed = []
            for j, name in enumerate(n.output):
                if name in exits:
                    n.output[j] = exits[name]
                    changed.append(name)
            rewritten.append(n)
            for name in changed:
                rewritten.append(helper.make_node('Cast', [exits[name]], [name], name=exits[name], to=TP.FLOAT))
        else:
            rewritten.append(n)
    assert len(entries) == 4, entries
    del graph.node[:]
    graph.node.extend(rewritten)
    return model


def audit_graph(original, graph, variant):
    typed = onnx.shape_inference.infer_shapes(graph, strict_mode=True)
    types = {v.name: v.type.tensor_type.elem_type for v in
             [*typed.graph.input, *typed.graph.output, *typed.graph.value_info]}
    initializers = {t.name: t for t in typed.graph.initializer}
    types.update({name: t.data_type for name, t in initializers.items()})
    old = {n.name: n for n in original.graph.node if n.op_type in ('Conv', 'ConvTranspose')}
    old_weights = {t.name: t for t in original.graph.initializer}
    want = TP.FLOAT if variant == 'full-f32' else TP.FLOAT16
    count = 0
    for node in typed.graph.node:
        if node.op_type not in ('Conv', 'ConvTranspose'):
            continue
        assert node.name in old and node.op_type == old[node.name].op_type
        assert node.attribute == old[node.name].attribute
        assert all(types[name] == want for name in [*node.input, *node.output]), node.name
        for new, prior in zip(node.input[1:], old[node.name].input[1:]):
            assert np.array_equal(numpy_helper.to_array(initializers[new]).astype(np.float32),
                                  numpy_helper.to_array(old_weights[prior]).astype(np.float32)), node.name
        count += 1
    assert count == 44
    assert [v.name for v in typed.graph.input] == ['half0', 'half1', 'time']
    assert [v.name for v in typed.graph.output] == [split.MID]
    assert all(v.type.tensor_type.elem_type == TP.FLOAT16 for v in [*typed.graph.input, *typed.graph.output])
    expected_casts = {'full-f32': 4, 'nonconv-f32': 92, 'flow-f32': 12}[variant]
    casts = [n for n in typed.graph.node if n.op_type == 'Cast' and n.name.startswith('__kirari_')]
    assert len(casts) == expected_casts
    half_nodes = [n.name for n in typed.graph.node if any(types.get(s) == TP.FLOAT16 for s in n.output)]
    eligible_half = {n.name for n in typed.graph.node if tower_node(n)} if variant == 'flow-f32' else set(old)
    assert all(n in eligible_half or n.startswith('__kirari_') for n in half_nodes), half_nodes[:8]
    if variant == 'flow-f32':
        assert all(all(types[s] == TP.FLOAT16 for s in [*n.input, *n.output]) for n in typed.graph.node
                   if tower_node(n))
    return {'conv_count': count, 'conv_weights_and_activations_dtype': TP.DataType.Name(want),
            'exact_weight_values': True, 'explicit_cast_count': len(casts), 'fp16_output_nodes': half_nodes,
            'input_output_fp16': True}


def inspect_precision(report, variant, cold_args):
    info = json.loads(report.read_text())
    assert cold_args.count('--noTF32') == 1
    assert all(t['DataType'] == 'Half' for t in info['I/O Tensors'])
    layers = info['Layers']
    weights = [r['Weights']['Type'] for r in layers if r.get('ParameterType') == 'Convolution' and 'Weights' in r]
    want = 'Float' if variant == 'full-f32' else 'Half'
    assert weights and all(v == want for v in weights), collections.Counter(weights)
    tactics = [r.get('TacticName', '') for r in layers]
    assert not any('tf32' in name.lower() for name in tactics), 'tactique TF32 exposée malgré --noTF32'
    floating = collections.Counter(t.get('Datatype') for r in layers for k in ('Inputs', 'Outputs')
                                   for t in r.get(k, []))
    assert floating['Float'] > 0, 'aucune frontière FP32 observée'
    return {'exposed_conv_weight_types': dict(collections.Counter(weights)),
            'exposed_layer_tensor_types': dict(floating), 'noTF32_argv': True,
            'explicit_tf32_tactic_names': 0, 'unexposed_accumulation_not_asserted': True}


def prepare(out, extractor, variants):
    split.require(out.resolve().parent == HERE and not out.exists(), 'dossier CPU neuf requis')
    out.mkdir()
    split.run(out, 'extract', [extractor, 'extract', split.MODEL, out / 'source-static.onnx'])
    split.attest(out / 'source-static.onnx', split.IFNET_SHA, split.IFNET_BYTES)
    original = onnx.load(out / 'source-static.onnx')
    sys.path.insert(0, str(split.ROOT / 'tools/bench/qualite'))
    from fp32 import promote
    orig = {t.name: t for t in original.graph.initializer}
    fp = promote(original)
    for t in fp.graph.initializer:
        a, b = numpy_helper.to_array(orig[t.name]), numpy_helper.to_array(t)
        assert np.array_equal(a.astype(b.dtype), b), f'poids modifié {t.name}'
    cpu = HERE / 'localize-cpu-sparse-v1'
    localize.validate_cpu(cpu)
    reference = localize.read(cpu / 'ifnet-oracle.f32', '<f4', localize.MID_SHAPE)
    inputs = {n: localize.feeds((n,))[n].astype(np.float16) for n in calibrate.NAMES[:3]}
    result = {}
    for variant in variants:
        graph = promote(original)
        if variant == 'nonconv-f32':
            graph = mixed_convs(graph, original)
        elif variant == 'flow-f32':
            graph = flow_promoted(graph, original)
        graph = wrap_io(graph)
        onnx.checker.check_model(graph, full_check=True)
        precision = audit_graph(original, graph, variant)
        path = out / f'{variant}.onnx'
        onnx.save(graph, path)
        s = localize.session(graph)
        prediction, = s.run(None, inputs)
        assert prediction.dtype == np.float16 and prediction.shape == localize.MID_SHAPE and np.isfinite(prediction).all()
        nodes = collections.Counter(n.op_type for n in graph.graph.node)
        result[variant] = {'sha256': split.sha(path), 'bytes': path.stat().st_size,
            'node_count': len(graph.graph.node), 'op_counts': dict(nodes), 'providers': s.get_providers(),
            'precision_audit': precision,
            'same_as_round_fp32_oracle': bool(np.array_equal(prediction, reference.astype(np.float16))),
            'ifnet_cpu_vs_fp32': localize.metrics(reference, prediction)}
    split.dump(out / 'identity.json', {'source_sha256': split.IFNET_SHA, 'variants': result})


def gpu(out, host, cpu, variant, second, scratch, expanded=False):
    split.require(out.resolve().parent == HERE and not out.exists() and scratch.parent == Path('/dev/shm') and
                  scratch.name.startswith('kirari-gmfss-precise-') and not scratch.exists(), 'scratch distinct requis')
    split.require(shutil.disk_usage('/dev/shm').free >= 1536 * split.MIB, 'scratch RAM insuffisant')
    if expanded:
        split.require(variant == 'nonconv-f32' and out.name.startswith('precise-nonconv-expanded-') and
                      'expanded' in scratch.name, 'diagnostic de taille explicite requis')
        old = HERE / 'precise-nonconv-gpu-v1'
        split.attest(old / 'cold.log', '5eceb9b04528dd1278b96dcec4aea3a8622d590ac9978ffc9d1d18d274b220d6')
        split.attest(old / 'cold.exit', '55e04a89f5c43d24e25b2f738c59a372c6ff39a7f9a79ab166fd85bc0310ab85')
        split.require((old / 'cold.exit').read_text().strip() == '-25' and
                      'Total Weights Memory: 227078272 bytes' in (old / 'cold.log').read_text(),
                      'aucune preuve du refus de taille précédent')
    receipt = json.loads((cpu / 'identity.json').read_text())
    model = cpu / f'{variant}.onnx'
    split.require(receipt['source_sha256'] == split.IFNET_SHA, 'source IFNet différente')
    split.attest(model, receipt['variants'][variant]['sha256'], receipt['variants'][variant]['bytes'])
    split.attest(cpu / 'source-static.onnx', split.IFNET_SHA, split.IFNET_BYTES)
    precision = audit_graph(onnx.load(cpu / 'source-static.onnx'), onnx.load(model), variant)
    historical, extra = split.baseline_fixture(), split.second_fixture(second.resolve())
    for item in (historical, extra):
        split.validate_fixture(*item)
    # Les bornes du challenge sont exactement celles du témoin rouge préexistant.
    split.attest(calibrate.RED_REFERENCE, calibrate.RED_REFERENCE_SHA)
    red = json.loads(calibrate.RED_REFERENCE.read_text())
    with split.gpu_lock(quiet=False):
        out.mkdir()
        split.dump(out / 'graphics.json', split.require_graphics_diagnostic())
        split.dump(out / 'model-precision.json', precision)
        scratch.mkdir()
        split.dump(out / 'scratch.json', {'path': str(scratch), 'scope': 'conserver jusqu’au verdict'})
        inputs, oracle = calibrate.emit(scratch / 'fixture')
        reference = scratch / 'reference113.f16'
        calibrate.prior.identities()
        split.attest(calibrate.prior.REFERENCE, split.REFERENCE113_SHA)
        calibrate.prior.infer(out, 'reference113', calibrate.prior.REFERENCE, inputs, reference, '113')
        split.attest(reference, red['baseline_sha256'])
        synthetic = inputs, oracle, reference, split.sha(reference)
        split.validate_fixture(*synthetic)
        split.dump(out / 'reference-bounds-before-candidate.json', red)
        plan, layers = scratch / 'ifnet.engine', out / 'ifnet-builder.layers.json'
        args = split.ifnet_builder_args(model, plan, layers)
        args.append('--noTF32')
        limit = 384 if variant == 'full-f32' or expanded else 192
        identities = split.runtime_identity()
        split.run(out, 'cold', args, seconds=240, exact_runtime=True, max_mib=limit)
        split.require(0 < plan.stat().st_size <= limit * split.MIB, 'plan hors budget')
        split.dump(out / 'identity.json', {'variant': variant, 'model_sha256': split.sha(model),
            'expanded_plan_diagnostic': expanded, 'plan_limit_mib': limit,
            'plan_sha256': split.sha(plan), 'plan_bytes': plan.stat().st_size,
            'runtime': {str(p): d for p, d in identities.items()}, 'probe_sha256': split.sha(host / 'run-split')})
        passed = []
        for label, item in [('synthetic', synthetic), ('historical', historical), ('second', extra)]:
            output, middle = scratch / f'{label}.f16', scratch / f'{label}-middle.f16'
            inspected = out / f'{label}.layers.json'
            split.run(out, f'{label}-infer', [host / 'run-split', 'infer', split.MODEL, plan, item[0], output,
                      inspected, middle], seconds=90, exact_runtime=True)
            try:
                split.compare(out, f'{label}-compare', item, output)
            finally:
                split.dump(out / f'{label}-inspector.json', split.inspect_files(layers, inspected))
                split.dump(out / f'{label}-precision.json', inspect_precision(inspected, variant, args))
            passed.append(label)
        split.dump(out / 'decision.json', {'numerical_pass': passed, 'expanded_plan_diagnostic': expanded,
            'scope': 'diagnostic isolé, aucune promotion'})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepare-cpu', action='store_true')
    p.add_argument('--local-authorized', action='store_true')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--extractor', type=Path)
    p.add_argument('--host', type=Path)
    p.add_argument('--cpu', type=Path)
    p.add_argument('--variant', choices=VARIANTS)
    p.add_argument('--prepare-variant', choices=VARIANTS)
    p.add_argument('--second', type=Path)
    p.add_argument('--scratch', type=Path)
    p.add_argument('--expanded-plan-diagnostic', action='store_true',
                   help='nonconv seulement, plafond 384 Mio distinct après refus SIGXFSZ attesté')
    a = p.parse_args()
    split.require(a.prepare_cpu != a.local_authorized, 'choisir un seul mode')
    if a.prepare_cpu:
        split.require(not a.expanded_plan_diagnostic, 'pas de budget GPU en CPU')
        prepare(a.out, a.extractor, (a.prepare_variant,) if a.prepare_variant else VARIANTS)
    else:
        gpu(a.out, a.host, a.cpu, a.variant, a.second, a.scratch, a.expanded_plan_diagnostic)


if __name__ == '__main__':
    main()
