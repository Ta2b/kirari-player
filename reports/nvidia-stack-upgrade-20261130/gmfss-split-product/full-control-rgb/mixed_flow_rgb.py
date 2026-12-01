"""CPU RGB continuation of genuine mixed-output GMFlow captures or an oracle rehearsal."""

import argparse
import gc
import os

import numpy as np

import mixed_flow_trt as gpu
import mixed_ifnet as direct
import probe as p


HISTORIC = p.HERE / 'result-v1'
IFNET = p.HERE / 'mixed-ifnet-gpu-v1'
TRANSLATION = 'mire-translation'
WHEN = np.float32(0.5)
IFNET_INPUTS = ('half0', 'half1', 'time')
WARPS = tuple(f'warped{side}_{level}' for side in range(2) for level in range(1, 4))


def load_array(path, dtype, shape, sha=None):
    if sha is not None:
        p.check(p.sha(path) == sha, f'identité {path.name}')
    result = np.fromfile(path, dtype).reshape(shape).astype(np.float32, copy=False)
    p.check(np.isfinite(result).all(), f'valeurs non finies {path.name}')
    return result


def checked_capture():
    folder = gpu.OUT
    decision = p.load(folder / 'decision.json')
    p.check(decision['model_sha'] == p.sha(gpu.MODEL) and
            decision['plan_sha'] == p.sha(folder / 'model.plan'), 'identité du plan GMFlow mixte')
    inspection = p.load(folder / 'inspection.json')
    for name in ('build', TRANSLATION):
        p.check(gpu.inspector(p.load(folder / f'{name}.layers.json')) == inspection, f'Inspector {name}')
    metrics = p.load(folder / f'{TRANSLATION}.metrics.json')
    p.check(set(metrics) == set(p.m3.OUTPUTS), 'neuf sorties GMFlow')
    return decision, {
        role: load_array(folder / gpu.raw_output_name(role, shape),
                         '<f4' if role in gpu.flow.FLOWS else '<f2', shape, metrics[role]['sha256'])
        for role, shape in p.m3.OUTPUTS.items()
    }


def checked_ifnet(prior):
    plan = p.load(IFNET / 'plan.json')
    decision = p.load(IFNET / 'decision.json')
    p.check(plan['plan_sha'] == prior['mixed_plan_sha'] == p.sha(IFNET / 'mixed.plan') and
            decision['results'][TRANSLATION]['raw_sha'] == prior['mixed_raw_sha'], 'identité IFNet mixte')
    raw, = (IFNET / TRANSLATION).glob('*.output.*.raw')
    return load_array(raw, '<f2', direct.SHAPE, prior['mixed_raw_sha'])


def fusion_sessions():
    mask = p.mask
    fusion = mask.fp32.promote(mask.onnx.load(p.mid.FUSION))
    if not any(value.name == direct.MID for value in fusion.graph.value_info):
        fusion.graph.value_info.append(mask.onnx.helper.make_tensor_value_info(
            direct.MID, mask.onnx.TensorProto.FLOAT, direct.SHAPE))
    extractor = mask.onnx.utils.Extractor(fusion)
    ifnet = mask.session(extractor.extract_model(list(IFNET_INPUTS), [direct.MID]).SerializeToString())
    gridnet = mask.session(extractor.extract_model([direct.MID, *WARPS], ['out']).SerializeToString())
    return ifnet, gridnet


def flow_map(bindings):
    return {motion: bindings[role] for motion, role in p.mask.FLOW.items()}


def run_case(name, entry, historical, prior_ifnet, sessions, splat, candidate, *, attribution=None):
    mask = p.mask
    case = p.CPU / name
    source = load_array(case / 'input.f16', '<f2', p.m3.SHAPE, entry['input_sha256'])
    pair_model = mask.session(mask.fp32.promoted_bytes(str(p.mid.PAIR)))
    pair = mask.run_named(pair_model, {'frames': source})
    del pair_model, source
    gc.collect()
    oracle = {role: load_array(case / entry['outputs'][role]['file'], '<f4', shape,
                               entry['outputs'][role]['sha256']) for role, shape in p.m3.OUTPUTS.items()}
    old = {role: load_array(p.raw_path(HISTORIC / name, role), '<f2', shape)
           for role, shape in p.m3.OUTPUTS.items()}
    oracle_flows = flow_map(oracle)
    old_flows = flow_map(old)
    tail = mask.session(str(mask.TAIL_PATH))
    ideal_metrics = mask.run_named(tail, {mask.METRIC: oracle[mask.METRIC]})
    old_metrics = mask.run_named(tail, {mask.METRIC: old[mask.METRIC]})
    p.check(all(np.array_equal(pair[key][:, :2], oracle_flows[key]) and
                np.array_equal(pair[key][:, 2:3], ideal_metrics[metric]) for key, metric in mask.TAIL.items())
            and all(np.array_equal(pair[k], oracle[k]) for k in ('half0', 'half1')), f'oracle paire {name}')
    ifnet, gridnet = sessions
    time = np.array([[[[WHEN]]]], np.float32)

    def middle(bindings):
        return mask.run_named(ifnet, {'half0': bindings['half0'], 'half1': bindings['half1'], 'time': time})[direct.MID]

    def final(bindings, flows, metrics, mid):
        inputs = dict(pair, half0=bindings['half0'], half1=bindings['half1'])
        warps = p.fusion_inputs(inputs, flows, metrics, splat, float(WHEN))
        return mask.run_named(gridnet, {direct.MID: mid, **{key: warps[key] for key in WARPS}})['out']

    ideal_middle = middle(oracle)
    reference = final(oracle, oracle_flows, ideal_metrics, ideal_middle)
    prior = historical['results'][name]['timepoints']['0.5']
    historic_rgb = final(old, old_flows, old_metrics, middle(old))
    p.check(mask.arr_sha(reference) == prior['oracle_sha'] and
            mask.arr_sha(historic_rgb) == prior['candidate_sha'], f'RGB témoin {name}')
    fixed_middle = checked_ifnet(prior_ifnet) if name == TRANSLATION else ideal_middle
    fixed_rgb = final(old, old_flows, old_metrics, fixed_middle)
    if name == TRANSLATION:
        p.check(mask.arr_sha(fixed_rgb) == prior_ifnet['results']['actual_mixed_ifnet']['sha'], 'RGB IFNet fixé')

    mixed_bindings = candidate if candidate is not None else {**old, **{r: oracle[r] for r in gpu.flow.FLOWS}}
    mixed_flows = flow_map(mixed_bindings)
    rerounded = {key: value.astype('<f2').astype(np.float32) for key, value in mixed_flows.items()}
    mixed_rgb = final(old, mixed_flows, old_metrics, fixed_middle)
    rounded_rgb = final(old, rerounded, old_metrics, fixed_middle)

    def row(value):
        return {'rgb_sha': mask.arr_sha(value), 'rgb_vs_oracle': mask.rgb_metrics(reference, value)}

    result = {
        'oracle_rgb_sha': mask.arr_sha(reference),
        'direct_ifnet': 'TensorRT mixte observé' if name == TRANSLATION else 'oracle FP32 indépendant',
        'historical_full_control': row(historic_rgb),
        'same_ifnet_historical_flows_f16': row(fixed_rgb),
        'same_ifnet_candidate_flows_rounded_f16': row(rounded_rgb),
        'same_ifnet_candidate_flows_f32': row(mixed_rgb),
        'candidate_f32_vs_rounded_same_context': mask.rgb_metrics(mixed_rgb, rounded_rgb),
    }
    if candidate is not None:
        metrics = mask.run_named(tail, {mask.METRIC: candidate[mask.METRIC]})
        result['all_candidate_gmflow_ports'] = row(final(candidate, mixed_flows, metrics, fixed_middle))
        result['nonflow_ports_match_historical'] = {key: np.array_equal(old[key], candidate[key])
                                                   for key in old.keys() - gpu.flow.FLOWS}
        if attribution == 'boundary-attribution':
            restored_half = {**candidate, 'half0': oracle['half0'], 'half1': oracle['half1']}
            result['boundary_attribution'] = {
                'candidate': result['all_candidate_gmflow_ports'],
                'reference_half_for_splat': row(final(restored_half, mixed_flows, metrics, fixed_middle)),
                'reference_flows': row(final(candidate, oracle_flows, metrics, fixed_middle)),
                'reference_half_for_splat_and_flows': row(final(restored_half, oracle_flows, metrics, fixed_middle)),
                'reference_ifnet': row(final(candidate, mixed_flows, metrics, ideal_middle)),
                'reference_half_for_splat_and_ifnet': row(final(restored_half, mixed_flows, metrics, ideal_middle)),
            }
        if attribution == 'flow-port-attribution':
            flow_groups = {
                f'level_{level}': [key for key in mixed_flows if key.endswith(f'_{level}')]
                for level in range(1, 4)
            }
            p.check(all(len(keys) == 2 for keys in flow_groups.values())
                    and {key for keys in flow_groups.values() for key in keys} == set(mixed_flows),
                    'six flots regroupés par niveau')
            for key in sorted(mixed_flows):
                flow_groups[key] = [key]
            result['flow_port_attribution'] = {}
            for label, keys in flow_groups.items():
                restored = {**mixed_flows, **{key: oracle_flows[key] for key in keys}}
                result['flow_port_attribution'][label] = {
                    'reference_flows': keys,
                    'render': row(final(candidate, restored, metrics, fixed_middle)),
                }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tensorrt-capture', action='store_true')
    attribution = parser.add_mutually_exclusive_group()
    attribution.add_argument('--attribute-boundaries', action='store_const', dest='attribution',
                             const='boundary-attribution', help='Isole les frontières RGB, flot et IFNet')
    attribution.add_argument('--attribute-flow-ports', action='store_const', dest='attribution',
                             const='flow-port-attribution', help='Isole chaque niveau et direction du flot')
    args = parser.parse_args()
    if args.attribution and not args.tensorrt_capture:
        parser.error('une attribution demande --tensorrt-capture')
    p.check(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'évaluation CPU, GPU masqué')
    mode = 'capture' if args.tensorrt_capture else 'rehearsal'
    if args.attribution:
        mode = args.attribution
    output = HISTORIC / f'mixed-flow-rgb-{mode}.json'
    p.check(not output.exists(), 'résultat neuf')
    manifest, _ = p.preflight()
    p.check(p.verify_capture(HISTORIC, manifest)['historical_raw_sha_matches'] == 27, 'capture historique')
    historical = p.load(HISTORIC / 'rgb-summary.json')
    prior_ifnet = p.load(HISTORIC / 'mixed-ifnet-rgb.json')
    decision, candidate = checked_capture() if args.tensorrt_capture else (None, None)
    cases = (TRANSLATION,) if args.tensorrt_capture else p.CASES
    sessions = fusion_sessions()
    library, splat = p.mask.splat_bridge()
    results = {}
    for name in cases:
        rows = run_case(name, manifest['cases'][name], historical, prior_ifnet, sessions, splat, candidate,
                        attribution=args.attribution)
        if args.attribution:
            control = p.load(HISTORIC / 'mixed-flow-rgb-capture.json')['results'][name]
            p.check(rows['all_candidate_gmflow_ports']['rgb_sha'] == control['all_candidate_gmflow_ports']['rgb_sha'],
                    'RGB du candidat FP32 inchangé')
        results[name] = rows
        stats = [rows[key]['rgb_vs_oracle']['psnr_global_db'] for key in
                 ('same_ifnet_historical_flows_f16', 'same_ifnet_candidate_flows_rounded_f16',
                  'same_ifnet_candidate_flows_f32')]
        print(f'{name} : ancien {stats[0]:.4f}, candidat arrondi {stats[1]:.4f}, candidat FP32 {stats[2]:.4f} dB',
              flush=True)
    p.dump(output, {'complete': True, 'new_gpu_work': False, 'mode': 'oracle_rehearsal' if mode == 'rehearsal' else mode,
                    'm3_candidate': decision, 'results': results, 'admission': 'aucune, diagnostic à t=.5'})


if __name__ == '__main__':
    main()
