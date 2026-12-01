"""M3 : GMFlow TensorRT 11.5, neuf sorties FP16, oracle CPU FP32 et routes MHA.

`prepare` ne touche pas au GPU. `run` exige le verrou GPU externe de Kirari.
Le filtre global multi-sorties de trtexec n'est PAS une preuve de parité.
"""
import argparse
from collections import Counter
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'qualite'))


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


SHAPE = (1, 6, 1152, 1920)
MODEL_SHA256 = 'd69a40b565a3bf7041523f045ddc6b53cac724228a68b51211b4a4e2104cef6a'
OUTPUTS = {'/metricnet/Concat_30_output_0': (1,14,576,960),
           '/Div_1_output_0': (1,2,576,960), '/Mul_2_output_0': (1,2,288,480),
           '/Mul_3_output_0': (1,2,144,240), '/Div_2_output_0': (1,2,576,960),
           '/Mul_4_output_0': (1,2,288,480), '/Mul_5_output_0': (1,2,144,240),
           'half0': (1,3,576,960), 'half1': (1,3,576,960)}
AXES = (('mha_fusion:v2:flash_tiled', ('on', 'off')),
        ('mha_fusion:v2_prologue_fusion', ('on', 'off')),
        ('mha_fusion:hide_load_latency', ('off', 'on')))
ROUTE = ' '.join(f'-{key}=[{"|".join(values)}]' for key, values in AXES)
MIN_FREE = 1536 * 1024**2  # réserve du disque partagé, jamais supprimer une preuve antérieure
CASE_NAMES = ('real-ab', 'real-bc', 'mire-translation', 'mire-occlusion')


def require(test, message):
    if not test:
        raise RuntimeError(message)


def available(path, additional=0):
    require(shutil.disk_usage(path).free >= MIN_FREE + additional, 'réserve disque insuffisante')


def run_cmd(args, directory, label, *, cwd=None, timeout=1800):
    args = list(map(str, args))
    write_json(directory / f'{label}.command.json', args)
    with (directory / f'{label}.log').open('w') as log:
        subprocess.run(args, cwd=cwd or directory, stdout=log, stderr=subprocess.STDOUT,
                       timeout=timeout, check=True)


def contract(document):
    expected = {'frames': SHAPE, **OUTPUTS}
    tensors = document['I/O Tensors']
    require(len(tensors) == len(expected), 'nombre de bindings différent')
    observed = {}
    for tensor in tensors:
        name = tensor['Name']
        wanted = 'Input' if name == 'frames' else 'Output'
        profiles = tensor['ProfileInfo']
        require(name in expected and name not in observed and tuple(tensor['Dimensions']) == expected[name]
                and tensor['IOMode'] == wanted and tensor['DataType'] == 'Half' and tensor['Location'] == 'Device'
                and tensor['IsShapeInferenceIO'] is False and len(profiles) == 1
                and re.search(r'\bkLINEAR\b', profiles[0]['Format']), f'contrat de binding invalide : {name}')
        if name == 'frames':
            require(all(tuple(profiles[0].get(k, ())) == SHAPE for k in ('MinShape', 'OptShape', 'MaxShape')),
                    'profil d’entrée non fixe')
        observed[name] = {'mode': wanted, 'shape': list(expected[name]), 'dtype': 'Half', 'format': 'kLINEAR'}
    return observed


def inspection(document):
    layers = document['Layers']
    mha = []
    for layer in layers:
        # Compter le motif compilateur explicitement reconnu, pas les noms ONNX contenant attention.
        if layer.get('LayerType') == 'kgen' and '_gemm_mha_v2' in layer.get('TacticName', ''):
            dims = lambda side: [{k:t.get(k) for k in ('Dimensions','Strides','StrideOrder','Datatype','Format')} for t in layer.get(side, [])]
            mha.append({'tactic': layer.get('TacticName'), 'inputs': dims('Inputs'), 'outputs': dims('Outputs')})
    counts = Counter(layer.get('LayerType', '?') for layer in layers)
    return {'layers': len(layers), 'counts': dict(counts), 'mha_count': len(mha),
            'mha_signature': sorted(json.dumps(row, sort_keys=True) for row in mha),
            'mha_structure': sorted(json.dumps({k:row[k] for k in ('inputs','outputs')},sort_keys=True) for row in mha),
            'metadata': document.get('Engine Metadata', {})}


def pad_pair(a, b):
    require(a.shape == b.shape == (3,1080,1920) and np.isfinite(a).all() and np.isfinite(b).all(),
            'sources RGB non finies ou de forme différente')
    require(min(float(a.min()), float(b.min())) >= -.01 and max(float(a.max()), float(b.max())) <= 1.01,
            'sources RGB hors domaine')
    # gmfss_frames : fenêtre paire centrée, top=36, replicate=true, six plans A RGB puis B RGB.
    return np.pad(np.concatenate((a, b), axis=0)[None], ((0,0),(0,0),(36,36),(0,0)), mode='edge').astype('<f2')


def read_triplet(directory):
    data = json.loads((directory / 'inputs.json').read_text())
    require(data.get('shape') == [1,3,1080,1920] and data.get('dtype') == '<f2'
            and len(data['frames']) == 3, 'reçu des sources RGB invalide')
    require([r['file'] for r in data['frames']] == ['A.f16','B.f16','C.f16'], 'ordre sources invalide')
    pts = [r['pts'] for r in data['frames']]
    require(all(type(t) is int for t in pts) and pts[0] < pts[1] < pts[2]
            and len({r['sha256'] for r in data['frames']}) == 3, 'PTS ou images non distincts')
    out = []
    for r in data['frames']:
        path = directory / r['file']
        require(digest(path) == r['sha256'], f'entrée modifiée : {path}')
        out.append(np.fromfile(path, dtype='<f2').reshape(3,1080,1920))
    return data, out


def mire_pair(occlusion):
    y, x = np.indices((1080,1920), dtype=np.int32)
    def scene(dx, dy, reveal):
        # Pas de wrap ni de bruit aléatoire : translations, grille fine, aplats, couleurs isoluma et occlusion.
        u, v = x-dx, y-dy
        rgb = np.stack(((u % 257)/256, (v % 193)/192, ((u//17+v//13)%2)*.75+.125)).astype(np.float32)
        sky = v < 240
        rgb[:, sky] = np.array([.1,.35,.8])[:,None]
        rgb[:, sky & (u % 23 == 0)] = .9
        stripes = (v > 800) & (u > 0) & (u < 1920)
        rgb[:, stripes & ((u//5)%2 == 0)] = np.array([1.,0.,0.])[:,None]
        rgb[:, stripes & ((u//5)%2 == 1)] = np.array([0.,.2126/.7152,0.])[:,None]
        if reveal:
            block = (x > 720) & (x < 1300) & (y > 210) & (y < 920)
            rgb[:,block] = np.array([.72,.08,.2])[:,None]
            rgb[:,block & ((x-y)%31 == 0)] = .98
        return rgb.astype('<f2')
    return pad_pair(scene(0,0,occlusion), scene(87 if occlusion else 12, -21 if occlusion else 5, False))


def graph_contract(model):
    import onnx
    graph = onnx.load(model).graph
    def desc(v):
        t = v.type.tensor_type
        require(t.elem_type == onnx.TensorProto.FLOAT16, f'onnx type différent : {v.name}')
        return v.name, tuple(d.dim_value for d in t.shape.dim) if t.HasField('shape') else None
    outputs = dict(map(desc, graph.output))
    # Le dérivé de production omet les formes des sorties dans le protobuf.
    # Les formes effectives restent obligatoires dans ORT et l'Inspector avant tout chrono.
    require(len(graph.input) == 1 and dict(map(desc, graph.input)) == {'frames': SHAPE}
            and len(graph.output) == len(OUTPUTS) and outputs.keys() == OUTPUTS.keys()
            and all(shape is None or shape == OUTPUTS[name] for name, shape in outputs.items()),
            'ONNX différent du dérivé GMFlow statique de production')


def prepare(args):
    import fp32
    import onnxruntime as ort
    require(digest(args.model)==MODEL_SHA256,'dérivé GMFlow différent du manifeste de production M3')
    graph_contract(args.model)
    receipt, images = read_triplet(args.triplet)
    available(args.out.parent, 450*1024**2)
    args.out.mkdir()
    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    options.inter_op_num_threads = 1
    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = False
    sess = ort.InferenceSession(fp32.promoted_bytes(str(args.model)), options, providers=['CPUExecutionProvider'])
    require(sess.get_providers() == ['CPUExecutionProvider'] and [(i.name, i.type) for i in sess.get_inputs()] == [('frames','tensor(float)')]
            and {o.name: o.type for o in sess.get_outputs()} == {k:'tensor(float)' for k in OUTPUTS}, 'oracle CPU FP32 non attesté')
    manifest = {'schema': 1, 'model': str(args.model), 'model_sha256': digest(args.model), 'ort_version': ort.__version__,
                'providers': sess.get_providers(), 'source_receipt': receipt, 'cases': {}}
    for name, input_factory in zip(CASE_NAMES, (lambda: pad_pair(images[0],images[1]), lambda: pad_pair(images[1],images[2]),
                                                lambda: mire_pair(False), lambda: mire_pair(True)), strict=True):
        directory = args.out / name
        directory.mkdir()
        value = input_factory()
        inp = directory / 'input.f16'
        value.tofile(inp)
        outputs = sess.run(list(OUTPUTS), {'frames': value.astype(np.float32)})
        row = {'input_sha256': digest(inp), 'outputs': {}}
        for index, (role, output) in enumerate(zip(OUTPUTS, outputs, strict=True)):
            require(output.shape == OUTPUTS[role] and output.dtype == np.float32 and np.isfinite(output).all(),
                    f'oracle invalide : {name} {role}')
            path = directory / f'oracle-{index:02d}.f32'
            output.astype('<f4', copy=False).tofile(path)
            row['outputs'][role] = {'file': path.name, 'sha256': digest(path), 'shape': list(output.shape)}
        manifest['cases'][name] = row
        print('oracle CPU', name, flush=True)
    write_json(args.out / 'manifest.json', manifest)


def verify_prepare(args):
    manifest = json.loads((args.prepared / 'manifest.json').read_text())
    require(manifest['schema'] == 1 and manifest['model_sha256'] == digest(args.model) == MODEL_SHA256
            and manifest['providers'] == ['CPUExecutionProvider'] and set(manifest['cases']) == set(CASE_NAMES), 'oracle non associé au modèle')
    for name, row in manifest['cases'].items():
        case = args.prepared / name
        require((case / 'input.f16').stat().st_size == math.prod(SHAPE)*2
                and digest(case / 'input.f16') == row['input_sha256'] and set(row['outputs']) == set(OUTPUTS), 'mire non conforme')
        for i,(role, shape) in enumerate(OUTPUTS.items()):
            item = row['outputs'][role]
            path = case / f'oracle-{i:02d}.f32'
            require(item['file'] == path.name and item['shape'] == list(shape) and path.stat().st_size == math.prod(shape)*4
                    and digest(path) == item['sha256'], f'oracle non conforme {role}')
    return manifest


def metrics(actual, oracle, role):
    require(actual.shape == oracle.shape and actual.ndim == 4, 'formes métriques différentes')
    absolute = np.abs(actual.astype(np.float64)-oracle)
    nonfinite = int(np.count_nonzero(~np.isfinite(absolute)))
    if nonfinite:
        return {'nonfinite': nonfinite, 'psnr_db': -1., 'channels': []}
    def stats(ref, diff, peak):
        return {'psnr_db': float(10*np.log10(peak*peak/max(float(np.mean(diff*diff)),1e-30))),
                'max_abs': float(diff.max()), 'p99_abs': float(np.quantile(diff,.99)), 'peak': peak}
    fixed_peak = role.startswith('half')
    channels = [stats(oracle[:,c], absolute[:,c], 1. if fixed_peak else max(1.,float(np.max(np.abs(oracle[:,c])))))
                for c in range(actual.shape[1])]
    return {'nonfinite': 0, **stats(oracle,absolute,1. if fixed_peak else max(1.,float(np.max(np.abs(oracle))))), 'channels': channels}


def eligible(got, base, role):
    threshold = 55. if role.startswith('half') else 45.
    if got['nonfinite'] or got['psnr_db'] < threshold or not got['channels'] or any(c['psnr_db'] < threshold for c in got['channels']):
        return False
    if base is None:
        return True
    if base['nonfinite'] or len(got['channels']) != len(base['channels']):
        return False
    def guard(a,b):
        return (a['psnr_db'] >= b['psnr_db']-.5 and a['max_abs'] <= b['max_abs'] + max(.002,.1*b['max_abs'])
                and a['p99_abs'] <= b['p99_abs'] + max(.0002,.1*b['p99_abs']))
    return guard(got,base) and all(guard(a,b) for a,b in zip(got['channels'],base['channels'],strict=True))


def raw_filename(name, mode, shape):
    # TensorRT 11.5 sampleInference.cpp / common.h : genFilenameSafeString ; ces noms font <150 caractères.
    value = f'{name}.{mode}.{".".join(map(str,shape))}.fp16.raw'
    require(len(value) <= 150 and value.isascii(), 'nom raw inattendu')
    return re.sub(r'[^A-Za-z0-9._,\-]', '_', value)


def load_contract(path):
    document = json.loads(path.read_text())
    return contract(document), inspection(document)


def inference(args, plan, name, directory, base=None, report=None):
    directory.mkdir(parents=True)
    case = args.prepared / name
    source = case / 'input.f16'
    result = {}
    with tempfile.TemporaryDirectory(prefix='raw-',dir=directory) as scratch:
        cmd = [args.trtexec,f'--loadEngine={plan}',f'--loadInputs=frames:{source}', '--warmUp=0','--duration=0',
               '--iterations=1','--dumpRawBindingsToFile']
        if report:
            cmd.append(f'--exportLayerInfo={report}')
        run_cmd(cmd,directory,'infer',cwd=scratch,timeout=600)
        raw = Path(scratch)
        wanted = {raw_filename('frames','input',SHAPE), *(raw_filename(k,'output',v) for k,v in OUTPUTS.items())}
        require({p.name for p in raw.glob('*.raw')} == wanted, 'sorties raw manquantes/ambiguës')
        require(digest(raw/raw_filename('frames','input',SHAPE)) == digest(source), 'entrée TRT différente')
        for i,(role,shape) in enumerate(OUTPUTS.items()):
            path = raw/raw_filename(role,'output',shape)
            require(path.stat().st_size == math.prod(shape)*2, f'taille sortie TRT différente : {role}')
            actual = np.fromfile(path,dtype='<f2').reshape(shape)
            oracle = np.fromfile(case/f'oracle-{i:02d}.f32',dtype='<f4').reshape(shape)
            row = metrics(actual,oracle,role)
            row['eligible'] = eligible(row,base[role] if base else None,role)
            row['sha256_raw'] = digest(path)
            row['bit_identical_to_baseline'] = bool(base and row['sha256_raw'] == base[role]['sha256_raw'])
            result[role] = row
        if base is None:
            # Garder les bruts du témoin (pas les copies d'entrée), supprimables seulement avec le banc.
            for role, shape in OUTPUTS.items():
                shutil.move(raw/raw_filename(role,'output',shape), directory/raw_filename(role,'output',shape))
        write_json(directory/'metrics.json',result)
    return result


def time_plan(args, plan, name, label, count):
    source = args.prepared/name/'input.f16'
    times = args.out/f'{label}.times.json'
    run_cmd([args.trtexec,f'--loadEngine={plan}',f'--loadInputs=frames:{source}','--useCudaGraph', '--noDataTransfers',
             '--warmUp=1000','--duration=0',f'--iterations={count}','--percentile=50,95,99',f'--exportTimes={times}'],args.out,label)
    values = np.array([r['computeMs'] for r in json.loads(times.read_text())])
    require(len(values) >= count and np.all(np.isfinite(values)&(values>0)), 'chrono incomplet')
    p50,p95,p99 = map(float,np.quantile(values,[.5,.95,.99]))
    return {'label':label,'case':name,'count':len(values),'p50_ms':p50,'p95_ms':p95,'p99_ms':p99}


def route_key(text):
    fields = text.split()
    pairs = dict(s.removeprefix('-').split('=',1) for s in fields)
    require(len(fields)==len(pairs)==len(AXES) and set(pairs)=={k for k,_ in AXES} and all(pairs[k] in v for k,v in AXES), 'route inattendue')
    return tuple(pairs[k] for k,_ in AXES)


def expected_routes(search):
    start = tuple(v[0] for _,v in AXES)
    if search == 'fast':
        return {start,*(tuple(AXES[j][1][1] if j==i else start[j] for j in range(len(AXES))) for i in range(len(AXES)))}
    return set(itertools.product(*(v for _,v in AXES)))


def compare_timing(results):
    decisions = []
    for name in CASE_NAMES[:2]:
        a = [r for r in results if r['case']==name and r['variant']=='base']
        b = [r for r in results if r['case']==name and r['variant']=='candidate']
        require(len(a)==len(b)==2, 'ABBA incomplet')
        ap,bp = ([r['p50_ms'] for r in group] for group in (a,b))
        gain = float(1-np.median(bp)/np.median(ap))
        robust = gain>=.02 and min(ap)>max(bp)
        tails_ok = all(np.median([r[k] for r in b]) <= max(r[k] for r in a) for k in ('p95_ms','p99_ms'))
        decisions.append({'case':name,'gain':gain,'robust':bool(robust),'tails_ok':bool(tails_ok)})
    return decisions


def campaign(args):
    verify_prepare(args)
    old_binding, old_insp = load_contract(args.production_inspector)
    require(old_insp['mha_count']>0,'MHA non reconnu sur le témoin de production')
    available(args.out.parent,600*1024**2)
    args.out.mkdir()
    identity = {'trtexec_sha256':digest(args.trtexec),'model_sha256':digest(args.model),
                'prepared_manifest_sha256':digest(args.prepared/'manifest.json'),'production_inspector_sha256':digest(args.production_inspector),
                'builder_level':5,'tiling_level':3,'route':ROUTE,'quality':'45 mouvement+metric,55 RGB par sortie et canal, garde relative Kirari'}
    write_json(args.out/'identity.json',identity)
    write_json(args.out/'production-inspection.json',old_insp)
    build = [args.trtexec,f'--onnx={args.model}','--builderOptimizationLevel=5','--tilingOptimizationLevel=3',
             '--inputIOFormats=chw','--outputIOFormats=chw','--profilingVerbosity=detailed']
    # Pas de cache de tactiques partagé : baseline neuf, mêmes options pour le tuner.
    baseline = args.out/'baseline.plan'
    inspector = args.out/'baseline.layers.json'
    prior = args.prior
    if args.search=='full':
        require(json.loads((prior/'decision.json').read_text())['extension_justified'] and
                json.loads((prior/'identity.json').read_text())==identity,'extension full sans preuve ou identité différente')
        baseline,inspector = prior/'baseline.plan',prior/'baseline.layers.json'
        base_metrics = {name:json.loads((prior/'baseline'/name/'metrics.json').read_text()) for name in CASE_NAMES}
    else:
        run_cmd([*build,f'--saveEngine={baseline}',f'--exportLayerInfo={inspector}','--skipInference'],args.out,'baseline-build',timeout=3600)
        require('TensorRT v110500' in (args.out/'baseline-build.log').read_text(),'TensorRT 11.5 non attesté')
        base_metrics = {}
    base_binding, base_insp = load_contract(inspector)
    require(base_binding==old_binding,'bindings témoin changés')
    write_json(args.out/'baseline-inspection.json',base_insp)
    if not base_insp['mha_count']:
        write_json(args.out/'decision.json',{'extension_justified':False,'reason':'MHA non reconnu après construction baseline 11.5'})
        return
    if args.search=='fast':
        for name in CASE_NAMES:
            base_metrics[name] = inference(args,baseline,name,args.out/'baseline'/name)
    if not all(row['eligible'] for case in base_metrics.values() for row in case.values()):
        write_json(args.out/'decision.json',{'extension_justified':False,'reason':'plan témoin rouge face à oracle FP32 indépendant'})
        return
    tuner = [*build,f'--tuneBuildRoutes={ROUTE}',f'--tuningSearch={args.search}',f'--tuningTimeOut={args.tuning_timeout}',
             '--saveAllEngines',f'--saveEngine={args.out/"tuned.plan"}',f'--tuningCacheFile={args.out/"tuning.json"}',
             f'--loadInputs=frames:{args.prepared/"real-ab"/"input.f16"}', '--useCudaGraph','--noDataTransfers',
             '--warmUp=500','--duration=0','--iterations=100']
    write_json(args.out/'tuning-filter.json',{'internal_filter':False,'reason':'multi-sorties non qualifié pour ce binaire ; filtre externe exhaustif avant chrono de décision'})
    prior_hashes = {}
    if args.search=='full':
        # Copies petites (~21 Mio/plan), jamais de lien dur sur lequel le tuner pourrait écraser une preuve fast.
        for path in (prior/'tuning.json',*prior.glob('tuned.plan.iter*')):
            shutil.copy2(path,args.out/path.name)
            prior_hashes[path.name] = digest(path)
        tuner.append('--continue')
    run_cmd(tuner,args.out,'tuner',timeout=args.tuning_timeout+300)
    require(all(digest(args.out/n)==sha for n,sha in prior_hashes.items() if n!='tuning.json'),'plan fast écrasé dans extension')
    records = [r for line in (args.out/'tuning.json').read_text().splitlines() if line.strip() for r in [json.loads(line)] if 'iter' in r]
    keys = [route_key(r['build_route']) for r in records]
    complete = len(keys)==len(set(keys)) and set(keys)==expected_routes(args.search)
    write_json(args.out/'route-count.json',{'complete':complete,'seen':keys,'expected':sorted(expected_routes(args.search))})
    if not complete:
        write_json(args.out/'decision.json',{'extension_justified':False,'reason':'matrice de routes incomplète'}); return
    outcomes = []
    for record in records:
        label = f'route-{record["iter"]:02d}'
        directory = args.out/label
        plan = args.out/f'tuned.plan.iter{record["iter"]}'
        row = {'label':label,'plan':str(plan),'build_route':record['build_route'],'eligible':False}
        try:
            require(not record.get('crash') and plan.is_file() and plan.stat().st_size>0,'plan absent ou construction en échec')
            row['plan_sha256'] = digest(plan)
            parity = []
            for index,name in enumerate(CASE_NAMES):
                report = directory/'layers.json' if index==0 else None
                got = inference(args,plan,name,directory/name,base_metrics[name],report)
                parity.append(all(r['eligible'] for r in got.values()))
            binding,insp = load_contract(directory/'layers.json')
            require(binding==base_binding,'bindings candidat changés')
            write_json(directory/'inspection.json',insp)
            row['mha_changed'] = insp['mha_structure'] != base_insp['mha_structure']
            row['mha_tactics_changed'] = insp['mha_signature'] != base_insp['mha_signature']
            row['mha_structure_sha256'] = hashlib.sha256(json.dumps(insp['mha_structure']).encode()).hexdigest()
            row['mha_count'] = insp['mha_count']
            row['eligible'] = all(parity)
            if row['eligible']:
                row['prescreen'] = time_plan(args,plan,'real-ab',f'prescreen-{label}',100)
        except (RuntimeError,ValueError,OSError,KeyError,subprocess.SubprocessError) as error:
            row.update(eligible=False,error=str(error))
        outcomes.append(row)
        write_json(args.out/'routes.json',outcomes)
    admissible = [r for r in outcomes if r['eligible']]
    if not admissible:
        write_json(args.out/'decision.json',{'extension_justified':False,'reason':'aucune route ne passe les neuf sorties'}); return
    base_time = time_plan(args,baseline,'real-ab','prescreen-base',100)
    best = min(admissible,key=lambda r:r['prescreen']['p50_ms'])
    # Une différence entre le témoin et un nouveau build pourrait venir de la variabilité du tuning.
    # Pour motiver l'interaction full, demander une structure différente DANS les routes admissibles.
    mechanism = len({r['mha_structure_sha256'] for r in admissible}) > 1
    if not mechanism and best['prescreen']['p50_ms'] >= .98*base_time['p50_ms']:
        write_json(args.out/'decision.json',{'extension_justified':False,'reason':'aucune différence MHA et gain présélection <2%','best':best,'base':base_time}); return
    results=[]
    for name in CASE_NAMES[:2]:
        for idx,variant in enumerate(('base','candidate','candidate','base'),1):
            plan = baseline if variant=='base' else Path(best['plan'])
            row = time_plan(args,plan,name,f'abba-{name}-{idx}-{variant}',args.iterations)
            row['variant']=variant
            results.append(row)
            write_json(args.out/'abba.json',results)
    verdict = compare_timing(results)
    robust = all(r['robust'] and r['tails_ok'] for r in verdict)
    write_json(args.out/'decision.json',{'extension_justified':bool(args.search=='fast' and (mechanism or robust)),
               'mha_changed':mechanism,'robust_gain':robust,'best':best,'abba_cases':verdict,
               'scope':'GMFlow seul, ORT CPU FP32 poids livrés, chaîne/fusion/occlusions consommateur non qualifiées'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode',required=True)
    prep = sub.add_parser('prepare')
    for name in ('model','triplet','out'):
        prep.add_argument(f'--{name}',type=Path,required=True)
    prep.add_argument('--threads',type=int,default=4)
    run = sub.add_parser('run')
    for name in ('model','prepared','out','trtexec','production-inspector'):
        run.add_argument(f'--{name}',type=Path,required=True)
    run.add_argument('--search',choices=('fast','full'),default='fast')
    run.add_argument('--prior',type=Path)
    run.add_argument('--tuning-timeout',type=int,default=2400)
    run.add_argument('--iterations',type=int,default=200)
    args = parser.parse_args()
    for key,value in vars(args).items():
        if isinstance(value,Path):
            setattr(args,key,value.resolve())
    if args.out.exists() or not args.out.parent.is_dir():
        parser.error('sortie neuve et parent existant attendus')
    if args.mode=='prepare':
        if not 1<=args.threads<=16:
            parser.error('threads CPU entre 1 et 16')
        prepare(args)
    else:
        if args.iterations<100 or args.tuning_timeout<60 or (args.search=='full')!=(args.prior is not None):
            parser.error('100 mesures/60s minimum ; full exige --prior fast')
        campaign(args)


if __name__=='__main__':
    main()
