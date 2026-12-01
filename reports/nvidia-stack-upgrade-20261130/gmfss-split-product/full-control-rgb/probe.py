"""Load-only replay and independent FP32 RGB continuation of exact GMFlow full-control.

No build, no new weights, no change to the historic M3 decision; CPU preflight default.
"""
import argparse
import gc
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
mask_spec=importlib.util.spec_from_file_location('gmfss_mask_probe', HERE.parent/'mask-propagation-cpu/probe.py')
mask=importlib.util.module_from_spec(mask_spec);mask_spec.loader.exec_module(mask)

ROOT, BUILD, CPU, m3, mid = mask.ROOT, mask.BUILD, mask.CPU, mask.m3, mask.mid
from audit_fullcold_gmflow import split
sys.path.insert(0, str(ROOT / 'reports/portabilite-kirari-20261130/slang-cubecl/tfix-glue/backend-private-corrected-v1'))
from qualify_reader import graphics_preflight

FULL = BUILD / 'lot3-gmflow-full-control-20261129'
HIST = FULL / 'qualified'
PLAN = HIST / 'model.plan'
TRT = BUILD / 'trt-11.5-candidat'
TRTEXEC = TRT / 'oss-build/trtexec'
RUNTIME = TRT / 'TensorRT-11.5.0.63/lib'
CUDART = Path('/opt/cuda/lib64')
CASES = ('mire-translation', 'real-ab', 'real-bc')
FLIPS = {'mire-translation': [184, 187], 'real-ab': [0, 0], 'real-bc': [3, 2]}
CAP = 150_000_000
PIN = {
    PLAN: '60e95ecd5e7482347bddbd7933f8e8e1b13b6accf399b25ab17703e65c0fb3f7',
    TRTEXEC: 'c5549924c975b1e99d345684a2cbc4c0d0461d99a293c374e469e9fc441effe5',
    RUNTIME / 'libnvinfer.so.11': 'fb1235eeb11ba075da7289ddfd8b2e939071ab3e73d9bafc6828c7da4b03482b',
    FULL / 'variant/model.onnx': 'f7ee7aa3910a94f841935f73959f5c436bc70ad5ff3e778d2f04bf91981dbcf2',
    HIST / 'layers.json': '65324b94980f6b5342654315529eb34a148ee0c3cde6616a51dc4dad872f4bb0',
    HIST / 'inspection.json': '9c1a95babae776d066cf469eebfa914170a0d70da1b44f226d007502b8a99c9d',
    HIST / 'identity.json': '9249b9bdb7f7f118df5b89869b790a25bda9ec979723b7f310fe316b406547e2',
    HIST / 'decision.json': '83de30e5b8bd1af34f07757b0d2c6943fe656847ce0cb822ddd8704876fa3043',
    HIST / 'mire-translation/metrics.json': '937a0427a46ea4bd32574cbe1fb2656f81a4302b6197c7e30fea8a16c5606de9',
    HIST / 'real-ab/metrics.json': 'c44dd5c3d502e3e3adff15c7e43a6fe3247be6d25c999feb294918fcb3d17566',
    HIST / 'real-bc/metrics.json': 'f2236f92bbf8a284c8d58abdae3589df3d94ca0bdf0c89692322912f6865b838',
    mask.SOURCE: m3.MODEL_SHA256, CPU / 'manifest.json': mask.MANIFEST_SHA,
    mid.PAIR: mid.PAIR_SHA, mid.FUSION: mid.FUSION_SHA,
    mask.TAIL_PATH: 'adf9dcb181a90bf167a3d53e2b0f3ec45a21b2278fcc78b0e82f3765157b72e4',
    mask.LIB: '28008078912358452b636639292ec37978551d8d85070394618ff2889694f787',
}
check, sha, dump = mask.check, mask.sha, mask.dump


def load(p): return json.loads(p.read_text())


def raw_path(folder, role): return folder / m3.raw_filename(role, 'output', m3.OUTPUTS[role])


def env(out=None):
    e = dict(os.environ, LD_LIBRARY_PATH=f'{RUNTIME}:{CUDART}', CUDA_VISIBLE_DEVICES='0', CUDA_CACHE_DISABLE='1')
    for k in ('LD_PRELOAD', 'LD_AUDIT', 'LD_DEBUG', 'LD_DEBUG_OUTPUT'):
        e.pop(k, None)
    if out is not None:
        e.update(HOME=str(out), XDG_CACHE_HOME=str(out), LD_DEBUG='libs', LD_DEBUG_OUTPUT=str(out/'loader'))
    return e


def preflight():
    for p, h in PIN.items(): check(p.is_file() and sha(p) == h, f'identité: {p}')
    check(mask.ort.__version__ == '1.31.0', 'oracle ORT version')
    manifest = m3.verify_prepare(type('Args', (), {'prepared': CPU, 'model': mask.SOURCE})())
    graph=mask.onnx.load(mid.PAIR).graph;producers={o:n for n in graph.node for o in n.output}
    seen=set();nodes=[];pending=[v.name for v in graph.output if v.name.startswith(('feature','source'))]
    check(len(pending)==6,'FeatureNet boundaries')
    while pending:
        value=pending.pop()
        if value in seen:continue
        seen.add(value)
        if value in producers:
            node=producers[value];nodes.append(node.name);pending.extend(node.input)
    check(not (seen & set(m3.OUTPUTS)) and not any('flownet' in n.lower() or 'metricnet' in n.lower() for n in nodes), 'FeatureNet depends on GMFlow')
    ident = load(HIST/'identity.json')
    check(ident['precision_flags'] == ['--noTF32'] and ident['trtexec_sha256'] == PIN[TRTEXEC], 'recette historique')
    decision = load(HIST/'decision.json')
    check(not decision['eligible'] and decision['failures'] == [[k, mask.METRIC] for k in ('mire-translation','mire-occlusion')], 'décision M3 historique')
    doc = load(HIST/'layers.json')
    check(m3.inspection(doc) == load(HIST/'inspection.json') and m3.inspection(doc)['layers'] == 735 and m3.inspection(doc)['mha_count'] == 0, 'inspecteur historique')
    ldd = subprocess.check_output(['ldd', str(TRTEXEC)], env=env(), text=True, timeout=15)
    # trtexec links the parser normally and dlopens nvinfer; the actual nvinfer
    # load is checked from LD_DEBUG at replay, not inferred from ldd.
    check('not found' not in ldd and str(RUNTIME/'libnvonnxparser.so.11') in ldd, 'loader exact')
    outputs = 2*sum(math.prod(x) for x in m3.OUTPUTS.values())
    peak = len(CASES)*outputs + 2*math.prod(m3.SHAPE)
    check(peak + 8_000_000 < CAP and shutil.disk_usage(HERE).free > CAP + 350_000_000, 'budget scratch')
    for name in CASES:
        h = load(HIST/name/'metrics.json')
        check(set(h) == set(m3.OUTPUTS) and all(len(r['sha256_raw']) == 64 for r in h.values()), 'SHA historique 9 rôles')
        check([r for r,v in h.items() if not v['eligible']] == ([mask.METRIC] if name=='mire-translation' else []), 'verdict par cas')
    return manifest, {'plan_sha256_current':PIN[PLAN], 'historical_plan_sha_available':False, 'runtime_loader':ldd,
        'feature_independence':{'outputs':6,'ancestor_nodes':len(nodes),'gmflow_or_metric_dependency':False},
        'expected_outputs_per_case_bytes':outputs, 'peak_raw_bytes':peak, 'cap_bytes':CAP, 'M3_historical':decision,
        'identity_rule':'27/27 raw outputs SHA before RGB, same inspected graph and current plan SHA; historical plan file SHA absent'}


def scratch_check(out):
    size = sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
    check(size < CAP, 'scratch dépassé');return size


def verify_capture(out, manifest):
    check(sha(PLAN) == PIN[PLAN], 'plan modifié')
    for name in CASES:
        folder = out/name; historical = load(HIST/name/'metrics.json')
        check(m3.contract(load(folder/'layers.json')) == m3.contract(load(HIST/'layers.json')) and
              m3.inspection(load(folder/'layers.json')) == m3.inspection(load(HIST/'layers.json')),
              f'Inspector {name}')
        for role, shape in m3.OUTPUTS.items():
            path = raw_path(folder, role)
            check(path.stat().st_size == 2*math.prod(shape) and sha(path) == historical[role]['sha256_raw'], f'SHA historique {name}/{role}')
        oracle = manifest['cases'][name]['outputs'][mask.METRIC]
        ref = np.fromfile(CPU/name/oracle['file'], '<f4').reshape(m3.OUTPUTS[mask.METRIC])
        x = np.fromfile(raw_path(folder, mask.METRIC), '<f2').reshape(ref.shape)
        check(np.all(np.isin(x[:,12:14], (0,1))) and [int(np.count_nonzero(x[:,i]!=ref[:,i])) for i in (12,13)] == FLIPS[name], f'masques historiques {name}')
    return {'historical_raw_sha_matches':27,'cases':list(CASES),'mask_flips':FLIPS,'bytes':scratch_check(out),'M3_remains_red':True}


def capture(out, manifest, proof):
    check(out.parent == HERE and not out.exists(), 'répertoire neuf privé')
    out.mkdir();dump(out/'preflight.json', proof)
    with split.gpu_lock(quiet=False):
        graphics_preflight(out)
        for name in CASES:
            f = out/name;f.mkdir();inp = CPU/name/'input.f16'
            cmd = [str(TRTEXEC),f'--loadEngine={PLAN}',f'--loadInputs=frames:{inp}', '--warmUp=0','--duration=0','--iterations=1','--dumpRawBindingsToFile',f'--exportLayerInfo={f/"layers.json"}']
            check(cmd[:-1]==load(HIST/name/'infer.command.json'), 'arguments historiques modifiés')
            dump(f/'argv.json',cmd)
            with (f/'infer.log').open('x') as log:
                subprocess.run(cmd,cwd=f,env=env(f),stdout=log,stderr=subprocess.STDOUT,check=True,timeout=60)
            wanted = {raw_path(f,role).name for role in m3.OUTPUTS}
            input_copy = f/m3.raw_filename('frames','input',m3.SHAPE)
            check({p.name for p in f.glob('*.raw')} == wanted|{input_copy.name}, 'dump raw incomplet')
            check(sha(input_copy) == manifest['cases'][name]['input_sha256'], 'entrée différente')
            input_copy.unlink()  # copie brute transitoire identifiée, oracle immuable conservé
            loaded = [line.split('calling init:',1)[1].strip() for p in f.glob('loader.*') for line in p.read_text(errors='replace').splitlines() if 'calling init:' in line and line.strip().endswith('/libnvinfer.so.11')]
            check(loaded == [str(RUNTIME/'libnvinfer.so.11')], f'libnvinfer effectivement chargée: {loaded}')
            historical = load(HIST/name/'metrics.json')
            check(all(sha(raw_path(f,r)) == historical[r]['sha256_raw'] for r in m3.OUTPUTS), f'recapture divergente {name}')
            scratch_check(out)
    dump(out/'capture.json', verify_capture(out,manifest))


def fusion_inputs(pair, flows, metrics, fn, t):
    feeds = {'half0':pair['half0'],'half1':pair['half1'],'time':np.array([[[[t]]]],np.float32)}
    for side in (0,1):
        for level in (1,2,3):
            k=f'motion{side}_{level}';name=f'feature{side}_{level}' if level==1 else f'source{side}_{level}'
            src=np.concatenate([pair[f'half{side}'],pair[name]],axis=1) if level==1 else pair[name]
            src=np.ascontiguousarray(src);motion=np.ascontiguousarray(np.concatenate([flows[k],metrics[mask.TAIL[k]]],axis=1));out=np.empty_like(src)
            _,c,h,w=src.shape
            check(fn(src,motion,out,w,h,c,t if side==0 else 1-t)==0 and np.isfinite(out).all(), 'splat indépendant')
            feeds[f'warped{side}_{level}']=out
    check({k:v.shape for k,v in feeds.items()}==mid.FUSION_SHAPES,'contrat fusion')
    return feeds


def evaluate(out, manifest):
    check(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and out.parent==HERE, 'CPU visible devices disabled')
    check((out/'capture.json').is_file() and verify_capture(out,manifest)['historical_raw_sha_matches']==27,'capture not authenticated')
    check(not (out/'rgb-summary.json').exists(),'résultat déjà présent')
    lib,fn=mask.splat_bridge();results={}
    for name in CASES:
        start=time.monotonic();case=CPU/name;proof=manifest['cases'][name]['outputs'];folder=out/name
        x=np.fromfile(case/'input.f16','<f2').reshape(m3.SHAPE).astype(np.float32)
        p=mask.session(mask.fp32.promoted_bytes(str(mid.PAIR)));pair=mask.run_named(p,{'frames':x});del p,x;gc.collect()
        check({k:v.shape for k,v in pair.items()}==mid.PAIR_SHAPES,'whole pair shape')
        oracle={k:np.fromfile(case/proof[k]['file'],'<f4').reshape(shape) for k,shape in m3.OUTPUTS.items()}
        full={k:np.fromfile(raw_path(folder,k),'<f2').reshape(shape).astype(np.float32) for k,shape in m3.OUTPUTS.items()}
        tail=mask.session(str(mask.TAIL_PATH));reference_metrics=mask.run_named(tail,{mask.METRIC:oracle[mask.METRIC]})
        controls={}
        for k,r in mask.FLOW.items():
            controls[k+'_flow']=mask.diff(pair[k][:,:2],oracle[r]);controls[k+'_metric']=mask.diff(pair[k][:,2:3],reference_metrics[mask.TAIL[k]])
        for k in ('half0','half1'):controls[k]=mask.diff(pair[k],oracle[k])
        dump(folder/'whole-pair-control.json',controls)
        check(all(r['bit_exact'] for r in controls.values()), f'whole-pair oracle splice differs {name}')
        flow0={k:oracle[r] for k,r in mask.FLOW.items()};flow1={k:full[r] for k,r in mask.FLOW.items()}
        pair1=dict(pair,half0=full['half0'],half1=full['half1']);metric1=mask.run_named(tail,{mask.METRIC:full[mask.METRIC]})
        f=mask.session(mask.fp32.promoted_bytes(str(mid.FUSION)))
        def run(pair,flows,metrics,t):
            v=mask.run_named(f,fusion_inputs(pair,flows,metrics,fn,t))['out'];check(v.shape==mid.OUT,'output RGB shape');return v
        row={'whole_pair_14_bit_exact':True,'mask_flips':FLIPS[name],'timepoints':{},'temporal_error_delta':{}}
        last_error=None;last_t=None
        for t in ((.25,.5,.75) if name=='mire-translation' else (.5,)):
            ref=run(pair,flow0,reference_metrics,t);act=run(pair1,flow1,metric1,t)
            row['timepoints'][str(t)]={'complete_gmflow_rgb':mask.rgb_metrics(ref,act),'oracle_sha':mask.arr_sha(ref),'candidate_sha':mask.arr_sha(act)}
            err=act-ref
            if last_error is not None:
                # Difference of candidate and reference temporal differences algebraically; no motion correspondence claim.
                row['temporal_error_delta'][f'{last_t}->{t}']=mask.rgb_metrics(last_error,err)
            last_error=err;last_t=t
            if name=='mire-translation' and t==.5:
                only=oracle[mask.METRIC].copy();only[:,12:14]=full[mask.METRIC][:,12:14]
                repaired=full[mask.METRIC].copy();repaired[:,12:14]=oracle[mask.METRIC][:,12:14]
                check(np.array_equal(only[:,:12],oracle[mask.METRIC][:,:12]) and np.array_equal(repaired[:,:12],full[mask.METRIC][:,:12]),'only masks changed')
                mo=run(pair,flow0,mask.run_named(tail,{mask.METRIC:only}),t)
                fixed=run(pair1,flow1,mask.run_named(tail,{mask.METRIC:repaired}),t)
                row['translation_midpoint_interventions']={'mask_only_vs_oracle':mask.rgb_metrics(ref,mo),'all_except_masks_vs_oracle':mask.rgb_metrics(ref,fixed),
                    'complete_vs_mask_only':mask.rgb_metrics(mo,act),'complete_vs_masks_repaired':mask.rgb_metrics(fixed,act)}
                del only,repaired,mo,fixed
            del ref,act;gc.collect()
        row['seconds_descriptive']=time.monotonic()-start;dump(folder/'rgb-summary.json',row);results[name]=row
        print(name,'complete RGB p99',row['timepoints']['0.5']['complete_gmflow_rgb']['p99_abs'],flush=True)
        del pair,pair1,oracle,full,tail,f,flow0,flow1,reference_metrics,metric1,last_error,err;gc.collect()
    dump(out/'rgb-summary.json',{'complete':True,'gpu':False,'M3_historical_34_of_36_eligible':False,'scope':'complete GMFlow outputs consumed by independent FP32 whole-pair features + MetricNet tail + softsplat + fusion; RGB descriptive, no new threshold or promotion; 3 cases, no occlusion replay', 'results':results,'bytes':scratch_check(out)})


def attribute(out, manifest):
    check(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and out.parent==HERE,'CPU only')
    check(verify_capture(out,manifest)['historical_raw_sha_matches']==27,'capture not authenticated')
    prior=load(out/'rgb-summary.json');check(prior['complete'] and not (out/'translation-continuous-attribution.json').exists(),'baseline complete/fresh attribution')
    name='mire-translation';case=CPU/name;folder=out/name;proof=manifest['cases'][name]['outputs']
    x=np.fromfile(case/'input.f16','<f2').reshape(m3.SHAPE).astype(np.float32)
    p=mask.session(mask.fp32.promoted_bytes(str(mid.PAIR)));pair=mask.run_named(p,{'frames':x});del p,x;gc.collect()
    check({k:v.shape for k,v in pair.items()}==mid.PAIR_SHAPES,'whole pair shape')
    oracle={k:np.fromfile(case/proof[k]['file'],'<f4').reshape(shape) for k,shape in m3.OUTPUTS.items()}
    full={k:np.fromfile(raw_path(folder,k),'<f2').reshape(shape).astype(np.float32) for k,shape in m3.OUTPUTS.items()}
    tail=mask.session(str(mask.TAIL_PATH));reference_metrics=mask.run_named(tail,{mask.METRIC:oracle[mask.METRIC]})
    checks=[np.array_equal(pair[k][:,:2],oracle[r]) and np.array_equal(pair[k][:,2:3],reference_metrics[mask.TAIL[k]]) for k,r in mask.FLOW.items()]
    check(all(checks) and all(np.array_equal(pair[k],oracle[k]) for k in ('half0','half1')),'whole-pair replay differs')
    flow0={k:oracle[r] for k,r in mask.FLOW.items()};flow1={k:full[r] for k,r in mask.FLOW.items()}
    pair1=dict(pair,half0=full['half0'],half1=full['half1'])
    continuous=oracle[mask.METRIC].copy();continuous[:,:12]=full[mask.METRIC][:,:12]
    check(np.array_equal(continuous[:,12:14],oracle[mask.METRIC][:,12:14]) and np.array_equal(continuous[:,:12],full[mask.METRIC][:,:12]),'continuous-only intervention')
    metric_continuous=mask.run_named(tail,{mask.METRIC:continuous});del continuous
    lib,fn=mask.splat_bridge();f=mask.session(mask.fp32.promoted_bytes(str(mid.FUSION)))
    def run(pair,flows,metrics):
        value=mask.run_named(f,fusion_inputs(pair,flows,metrics,fn,.5))['out'];check(value.shape==mid.OUT,'output RGB shape');return value
    ref=run(pair,flow0,reference_metrics);expected=prior['results'][name]['timepoints']['0.5']['oracle_sha']
    check(mask.arr_sha(ref)==expected,'RGB oracle replay differs')
    results={}
    for label,inputs in (('flow-only',(pair,flow1,reference_metrics)),('continuous-metric-only',(pair,flow0,metric_continuous)),('half-rgb-only',(pair1,flow0,reference_metrics))):
        actual=run(*inputs);metrics=mask.rgb_metrics(ref,actual)
        d=np.abs(ref[0,:,36:1116]-actual[0,:,36:1116]);ch,y,x=np.unravel_index(d.argmax(),d.shape)
        results[label]={'rgb':metrics,'rgb_sha':mask.arr_sha(actual),'max_coord_ch_y_x':[int(ch),int(y),int(x)],'reference':float(ref[0,ch,y+36,x]),'candidate':float(actual[0,ch,y+36,x])}
        print(label,metrics['psnr_global_db'],metrics['p99_abs'],metrics['max_abs'],flush=True)
        del actual,d;gc.collect()
    dump(out/'translation-continuous-attribution.json', {'complete':True,'gpu':False,'scope':'independent one-family interventions on exact captures, no gate changed; non-additive', 'oracle_sha':expected,'results':results,
        'complete_gmflow':prior['results'][name]['timepoints']['0.5']['complete_gmflow_rgb'],'without_mask_flips':prior['results'][name]['translation_midpoint_interventions']['all_except_masks_vs_oracle']})


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);mode=ap.add_mutually_exclusive_group();mode.add_argument('--capture',action='store_true');mode.add_argument('--evaluate',action='store_true');mode.add_argument('--attribute',action='store_true');ap.add_argument('--out',type=Path);args=ap.parse_args()
    manifest,proof=preflight()
    if args.capture or args.evaluate or args.attribute:
        check(args.out is not None,'--out required');out=args.out.resolve()
        if args.capture:capture(out,manifest,proof)
        elif args.attribute:attribute(out,manifest)
        else:evaluate(out,manifest)
    else:print(json.dumps(proof,indent=2))
