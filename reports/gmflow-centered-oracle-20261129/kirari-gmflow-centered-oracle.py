import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

ROOT = Path('/home/ta2b/Documents/Ultimate-Anime-VideoPlayer')
sys.path.insert(0, str(ROOT / 'tools/bench/span_native'))
from gmflow_m3 import OUTPUTS, CASE_NAMES, SHAPE, digest, eligible, metrics

MODEL = ROOT / 'build/chantier-nvidia/lot3-gmflow-full-control-20261129/variant/model.onnx'
CPU = ROOT / 'build/chantier-nvidia/lot3-gmflow-m3.AEiSBV/cpu'
CANDIDATE = Path('/tmp/kirari-gmflow-centered-candidate.onnx')
REPORT = Path('/tmp/kirari-gmflow-centered-oracle.json')
F = '/flownet/'
NAMES = {'p': 'Cast_59', 'q': 'Unsqueeze_118', 'coords': 'Add_11',
         'delta': 'Tile_5', 'mat': 'MatMul_2', 'invalid': 'Not',
         'q_nchw': 'Cast_52', 'result': 'Sub_7'}


def write_report(report):
    REPORT.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


def session(m):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    opts.log_severity_level = 3
    s = ort.InferenceSession(m.SerializeToString(), opts, providers=['CPUExecutionProvider'])
    assert s.get_providers() == ['CPUExecutionProvider']
    assert [(i.name, i.type, tuple(i.shape)) for i in s.get_inputs()] == [('frames', 'tensor(float16)', SHAPE)]
    assert {o.name: (o.type, tuple(o.shape)) for o in s.get_outputs() if o.name in OUTPUTS} == {
        k: ('tensor(float16)', v) for k, v in OUTPUTS.items()}
    return s


def static_graph():
    m = onnx.load(MODEL)
    assert digest(MODEL) == json.loads(MODEL.with_name('manifest.json').read_text())['model_sha256']
    onnx.checker.check_model(m)
    nodes = {n.name: n for n in m.graph.node}
    names = {role: nodes[F + k].output[0] for role, k in NAMES.items()}
    assert list(nodes[F+'MatMul_2'].input) == [names['p'], names['coords']]
    assert list(nodes[F+'Add_11'].input) == [names['q'], names['delta']]
    assert list(nodes[F+'Sub_7'].input) == [nodes[F+'Transpose_17'].output[0], names['q_nchw']]
    consumers = lambda value: {n.name for n in m.graph.node if value in n.input}
    assert consumers(names['coords']) == {F+'Gather_55', F+'Gather_56', F+'MatMul_2'}
    assert consumers(names['delta']) == {F+'Add_11'}
    assert consumers(names['p']) == {F+'MatMul_2'}
    assert consumers(names['mat']) == {F+'Squeeze'}
    inf = onnx.shape_inference.infer_shapes(m, check_type=True)
    tensors = {v.name: v for v in list(inf.graph.input)+list(inf.graph.value_info)+list(inf.graph.output)}
    for k, name in names.items():
        assert tensors[name].type.tensor_type.elem_type == (onnx.TensorProto.BOOL if k == 'invalid' else onnx.TensorProto.FLOAT)
    return m, names


def instrument(m, names):
    copy = onnx.ModelProto()
    copy.CopyFrom(m)
    ranks = {'p': 4, 'q': 4, 'coords': 4, 'delta': 4, 'mat': 4,
             'invalid': 3, 'q_nchw': 4, 'result': 4}
    for k, name in names.items():
        copy.graph.output.append(onnx.helper.make_tensor_value_info(name,
            onnx.TensorProto.BOOL if k == 'invalid' else onnx.TensorProto.FLOAT, [None]*ranks[k]))
    onnx.checker.check_model(copy)
    return copy


def local(t):
    p, q, coords, delta, mat, invalid, q_nchw, flow = [t[k] for k in NAMES]
    assert all(a.dtype == np.float32 and np.isfinite(a).all() for a in (p,q,coords,delta,mat,q_nchw,flow))
    assert invalid.dtype == np.bool_
    assert p.ndim == q.ndim == coords.ndim == delta.ndim == mat.ndim == 4
    B,N,U,K = p.shape
    print('tap shapes', {k: list(v.shape) for k,v in t.items()}, flush=True)
    assert U == 1 and coords.shape == (B,N,K,2) and delta.shape == (B,1,K,2) and q.shape == mat.shape == (B,N,1,2)
    assert invalid.shape == (B,N,K)
    qflat = q_nchw.transpose(0,2,3,1).reshape(B,N,1,2)
    assert np.array_equal(q,qflat)
    assert np.array_equal(coords, q+delta)
    assert np.all(delta == np.rint(delta)) and np.all(p >= 0)
    assert np.count_nonzero(p.squeeze(2)[invalid]) == 0 and np.all(invalid.sum(-1) < K)
    fflat = flow.transpose(0,2,3,1).reshape(B,N,1,2)
    assert np.array_equal(fflat, mat-q)
    sums = p.sum(-1, dtype=np.float64)
    assert np.max(np.abs(sums-1)) < 1e-5
    # Les probabilités float observées sont normalisées de nouveau en float64.
    # On traite par tranches pour limiter la mémoire ; aucune écriture de tenseur.
    prev_l2 = center_l2 = 0.0
    prev_max = center_max = 0.0
    count = 0
    for i in range(0,N,256):
        chunk = slice(i,i+256)
        prob = p[:,chunk]
        offsets = delta
        truth = (prob.astype(np.float64) @ offsets.astype(np.float64)) / sums[:,chunk,:,None]
        center = prob @ offsets
        a = np.abs(fflat[:,chunk]-truth)
        b = np.abs(center-truth)
        prev_l2 += float(np.sum(a*a))
        center_l2 += float(np.sum(b*b))
        prev_max = max(prev_max,float(a.max()))
        center_max = max(center_max,float(b.max()))
        count += truth.size
    return {'shapes': {k: list(v.shape) for k,v in t.items()},
            'dtypes':{k: str(v.dtype) for k,v in t.items()},
            'delta_max_abs':float(np.abs(delta).max()), 'invalid_count':int(invalid.sum()),
            'invalid_nonzero':0, 'probability_sum_max_error':float(np.abs(sums-1).max()),
            'old_rmse':math.sqrt(prev_l2/count), 'old_max_abs':prev_max,
            'center_rmse': math.sqrt(center_l2/count), 'center_max_abs':center_max,
            'rmse_reduction': math.sqrt(prev_l2/max(center_l2,1e-300))}


def run(m,names,report,candidate=False,untapped=False):
    stage = 'candidate' if candidate else ('untapped_baseline' if untapped else 'baseline')
    taps = not (candidate or untapped)
    s = session(instrument(m,names) if taps else m)
    manifest = json.loads((CPU/'manifest.json').read_text())
    assert manifest['providers'] == ['CPUExecutionProvider']
    for case in CASE_NAMES:
        print(stage, case, 'start', flush=True)
        case_dir = CPU/case
        rec = manifest['cases'][case]
        assert digest(case_dir/'input.f16') == rec['input_sha256']
        inp = np.fromfile(case_dir/'input.f16',dtype='<f2').reshape(SHAPE)
        out = s.run(list(OUTPUTS) + (list(names.values()) if taps else []), {'frames':inp})
        if taps:
            result = local(dict(zip(names,out[len(OUTPUTS):], strict=True)))
            report['local'][case] = result
            print('local',case, 'old rmse', result['old_rmse'], 'center rmse',result['center_rmse'],flush=True)
        rows = {}
        for i,(role,shape) in enumerate(OUTPUTS.items()):
            oracle_path = case_dir/f'oracle-{i:02d}.f32'
            assert digest(oracle_path) == rec['outputs'][role]['sha256']
            ref = np.fromfile(oracle_path, dtype='<f4').reshape(shape)
            got = metrics(out[i],ref,role)
            base = report['baseline'][case][role]['metrics'] if candidate else None
            rows[role] = {'metrics': got, 'absolute_pass': eligible(got,None,role), 'guard_pass':eligible(got,base,role)}
        report[stage][case] = rows
        print(stage,case,'pass',sum(r['guard_pass'] for r in rows.values()),'/',len(rows),flush=True)
        write_report(report)
        del out, inp


def main():
    m,names = static_graph()
    report = {'source_sha256':digest(MODEL),'oracle_manifest_sha256':digest(CPU/'manifest.json'),
              'ort_version':ort.__version__,'provider':['CPUExecutionProvider'],'threads':2,
              'source_opset':[(a.domain,a.version) for a in m.opset_import],
              'local':{},'baseline':{},'candidate':{}}
    run(m,names,report)
    assert all(r['center_rmse'] < r['old_rmse'] and r['center_max_abs'] < r['old_max_abs'] for r in report['local'].values())
    nodes = {n.name:n for n in m.graph.node}
    nodes[F+'MatMul_2'].input[1] = names['delta']
    sub = nodes[F+'Sub_7']
    sub.op_type = 'Identity'
    del sub.input[1:]
    onnx.checker.check_model(m)
    onnx.save(m,CANDIDATE)
    report['candidate_sha256'] = digest(CANDIDATE)
    write_report(report)
    run(m,names,report,True)
    for stage in ('baseline','candidate'):
        rows = [row for case in report[stage].values() for row in case.values()]
        report[stage+'_summary'] = {'absolute_pass': sum(row['absolute_pass'] for row in rows),
          'guard_pass':sum(row['guard_pass'] for row in rows),'total':len(rows),
          'worst_channel_psnr_db':min(c['psnr_db'] for row in rows for c in row['metrics']['channels'])}
    write_report(report)
    print('summary',report['baseline_summary'],report['candidate_summary'],flush=True)


if __name__ == '__main__':
    if '--verify-untapped' in sys.argv:
        report = json.loads(REPORT.read_text())
        m,names = static_graph()
        report['untapped_baseline']={}
        run(m,names,report,untapped=True)
        report['untapped_metrics_identical'] = all(
            report['baseline'][case][role]['metrics'] == report['untapped_baseline'][case][role]['metrics']
            for case in CASE_NAMES for role in OUTPUTS)
        for case in CASE_NAMES:
            for role in OUTPUTS:
                got=report['candidate'][case][role]
                got['untapped_guard_pass']=eligible(got['metrics'],report['untapped_baseline'][case][role]['metrics'],role)
        report['candidate_summary']['untapped_guard_pass']=sum(
            report['candidate'][case][role]['untapped_guard_pass'] for case in CASE_NAMES for role in OUTPUTS)
        write_report(report)
        print('untapped agreement',report['untapped_metrics_identical'],report['candidate_summary'],flush=True)
    else:
        main()
